"""Stage-1 Cross-Paper Panel Feature Extractor & Parquet Shard Emitter.

Designed to piggyback on ``batch_scanner/worker.py`` and GCE Spot scans with
zero extra figure downloads:

- Extracts subpanels using ``visual_forensics_v12.extract_panels`` plus
  recursive internal gutter splitting and wide-strip (up to 10:1 aspect)
  Western-blot / gel extraction.
- Filters out graphical abstracts, correction reprints, flat/text panels,
  low-entropy panels (``entropy < 3.5``), and bilevel vector art.
- Computes 512-D L2-normalized ``int8`` (SQ8) visual embeddings via a pluggable
  ``VisualEmbedder``:
    - Primary backend: SSCD-ResNet50 FP32 ONNX (``sscd_disc_mixup_fp32_v1``)
    - Deterministic lightweight fallback: ``MultiScaleDctColorEmbedder``
      (``dct_fallback_v1``) when ONNX weights are not locally available.
- Emits active single-channel CLAHE views (``R``, ``G``, ``B``) for dark
  fluorescence panels so GFP->RFP LUT swaps and single-channel DAPI reuse match
  directly across papers.
- Computes 216-D reflection- & gamma-invariant ``|DCT|`` ``int8`` descriptors
  for horizontal blot/gel strips (``w / h >= 1.8``).
- Accumulates records and auto-flushes zstd-compressed Parquet shards to local
  disk or ``gs://`` prefixes, with strict ``embedder_version`` provenance checks
  on read.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2 as cv
import numpy as np
from PIL import Image

from .detectors import visual_forensics_v12 as v12

SCHEMA_VERSION = "panel_index_v1"
SSCD_EMBEDDER_VERSION = "sscd_disc_mixup_int8_v1"
SSCD_FP32_EMBEDDER_VERSION = "sscd_disc_mixup_fp32_v1"
DCT_FALLBACK_EMBEDDER_VERSION = "dct_fallback_v1"
EMBED_DIM = 512
BLOT_DCT_DIM = 216

DEFAULT_MIN_ENTROPY = 3.5
DEFAULT_MAX_WHITE_FRAC = 0.78
DEFAULT_BLOT_MIN_ASPECT = 1.8
DEFAULT_BLOT_MAX_ASPECT = 10.0

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_TITLE_PUNCT_RX = re.compile(r"[^a-z0-9]+")


# ---------------------------------------------------------------------------
# Metadata & hashing helpers
# ---------------------------------------------------------------------------


def normalize_title(title: str | None) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for title dedup."""
    if not title:
        return ""
    return _TITLE_PUNCT_RX.sub(" ", title.lower()).strip()


def normalize_doi(doi: str | None) -> str:
    """Canonical lowercase DOI without URL prefixes."""
    if not doi:
        return ""
    s = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def make_panel_id(
    paper_id: str,
    figure: str,
    box: tuple[int, int, int, int],
    channel: str = "rgb",
) -> str:
    """Deterministic 24-hex panel identifier from ``paper_id|figure|xywh|channel``."""
    x, y, w, h = (int(v) for v in box)
    raw = f"{paper_id}|{figure}|{x},{y},{w},{h}|{channel}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def crop_sha256(crop: np.ndarray) -> str:
    """Deterministic SHA-256 of canonical uint8 array shape + bytes."""
    arr = np.ascontiguousarray(crop, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(f"{arr.shape}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def shannon_entropy(gray: np.ndarray) -> float:
    """8-bit grayscale Shannon entropy in bits (0..8)."""
    if gray.size == 0:
        return 0.0
    if gray.ndim == 3:
        gray = cv.cvtColor(gray, cv.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = hist[hist > 0] / float(gray.size)
    return float(-(probs * np.log2(probs)).sum())


def compute_phash64(image: np.ndarray) -> int:
    """64-bit DCT perceptual hash (``uint64``)."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA).astype(np.float32)
    dct = cv.dct(small)[:8, :8]
    ac = dct.ravel()[1:]
    med = float(np.median(ac))
    bits = (dct.ravel() > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def compute_dhash64(image: np.ndarray) -> int:
    """64-bit horizontal difference hash (``uint64``)."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for b in diff.ravel():
        val = (val << 1) | int(b)
    return val


def quantize_l2_int8(vec: np.ndarray) -> np.ndarray:
    """L2-normalize float vector(s) and apply scale-invariant max-abs SQ8 quantization.

    Maps each vector to ``[-127, 127]`` ``int8`` using its full dynamic range.
    Cosine similarity is invariant to positive scaling, preserving ~4 decimals
    of cosine precision in 1 byte/dim.
    """
    arr = np.asarray(vec, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = arr / safe_norms
    max_abs = np.max(np.abs(unit), axis=1, keepdims=True)
    scale = np.where(max_abs > 1e-12, 127.0 / max_abs, 0.0)
    q = np.clip(np.rint(unit * scale), -127, 127).astype(np.int8)
    return q[0] if is_1d else q


def serialize_authors_json(authors: Any) -> str:
    """Normalize author inputs into a compact JSON string."""
    if authors is None:
        return "[]"
    if isinstance(authors, str):
        stripped = authors.strip()
        if not stripped:
            return "[]"
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            parts = [p.strip() for p in re.split(r"[;|]", stripped) if p.strip()]
            return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    if isinstance(authors, (list, tuple)):
        return json.dumps(list(authors), ensure_ascii=False, separators=(",", ":"))
    return json.dumps([str(authors)], ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# D4 symmetry & channel normalization helpers
# ---------------------------------------------------------------------------


def d4_views(
    image: np.ndarray,
    *,
    include_inverted: bool = False,
    invert_all_d4: bool = False,
) -> list[tuple[str, np.ndarray]]:
    """Return the 8 D4 dihedral symmetry views ``(name, array)`` of ``image``.

    Views cover ``rot0``, ``rot90``, ``rot180``, ``rot270`` for both the
    original and horizontally flipped image (``hflip_*``).

    When ``include_inverted=True``, also appends polarity-inverted views
    (``255 - image``): ``inv_rot0`` & ``inv_hflip_rot0`` by default, or all 8
    inverted D4 orientations when ``invert_all_d4=True``.
    """
    flipped = np.ascontiguousarray(image[:, ::-1])
    views: list[tuple[str, np.ndarray]] = []
    for prefix, base in (("", image), ("hflip_", flipped)):
        for k, deg in ((0, 0), (1, 90), (2, 180), (3, 270)):
            arr = base if k == 0 else np.ascontiguousarray(np.rot90(base, k))
            views.append((f"{prefix}rot{deg}", arr))

    if include_inverted:
        inv = np.ascontiguousarray(255 - image)
        inv_flip = np.ascontiguousarray(inv[:, ::-1])
        if invert_all_d4:
            for prefix, base in (("inv_", inv), ("inv_hflip_", inv_flip)):
                for k, deg in ((0, 0), (1, 90), (2, 180), (3, 270)):
                    arr = base if k == 0 else np.ascontiguousarray(np.rot90(base, k))
                    views.append((f"{prefix}rot{deg}", arr))
        else:
            views.append(("inv_rot0", inv))
            views.append(("inv_hflip_rot0", inv_flip))
    return views


def normalize_channel_clahe(plane: np.ndarray) -> np.ndarray:
    """Percentile-stretch + CLAHE a single-channel 2D plane and replicate to 3-ch BGR."""
    gray = plane if plane.ndim == 2 else cv.cvtColor(plane, cv.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (0.5, 99.5))
    if high > low + 1e-3:
        stretched = np.clip(
            (gray.astype(np.float32) - float(low)) * (255.0 / float(high - low)),
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        stretched = gray.astype(np.uint8, copy=True)
    clahe = cv.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(stretched)
    return cv.cvtColor(clahe, cv.COLOR_GRAY2BGR)


def is_dark_fluorescence_panel(crop: np.ndarray) -> bool:
    """True for dark-background fluorescence micrographs in any active R/G/B channel.

    Unlike ``v12._is_dark_fluorescence`` (which checks only the blue/DAPI plane),
    this checks all three RGB planes so pure GFP (green) and pure RFP (red)
    micrographs are properly detected and receive cross-channel CLAHE views.
    """
    if crop.ndim != 3 or crop.shape[2] < 3:
        return False
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    if float(gray.mean()) >= 115.0:
        return False
    chroma = float(np.ptp(crop, axis=2).mean())
    if chroma <= 3.5:
        return False
    b, g, r = cv.split(crop)
    return max(float(b.std()), float(g.std()), float(r.std())) >= 6.0


def active_fluorescence_channels(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Return ``[(channel_name, 3ch_clahe_bgr), ...]`` for active R/G/B channels."""
    if crop.ndim != 3 or crop.shape[2] < 3:
        return []
    b, g, r = cv.split(crop)
    out: list[tuple[str, np.ndarray]] = []
    for name, plane in (("R", r), ("G", g), ("B", b)):
        std = float(plane.std())
        p99 = float(np.percentile(plane, 99.0))
        if std >= 6.0 and p99 >= 25.0:
            out.append((name, normalize_channel_clahe(plane)))
    return out


# ---------------------------------------------------------------------------
# Blot / Gel 216-D reflection- & gamma-invariant |DCT| descriptor
# ---------------------------------------------------------------------------


def rank_normalize_gray(image: np.ndarray) -> np.ndarray:
    """Monotonic gamma/contrast-invariant empirical mid-rank normalization in ``[-0.5, 0.5]``."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    arr = np.ascontiguousarray(gray, dtype=np.uint8)
    counts = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = float(arr.size)
    if total <= 0:
        return np.zeros_like(arr, dtype=np.float32)
    cdf_hi = np.cumsum(counts)
    cdf_lo = cdf_hi - counts
    lut = ((cdf_lo + 0.5 * counts) / total - 0.5).astype(np.float32)
    return lut[arr]


def extract_blot_dct_int8(crop: np.ndarray) -> np.ndarray:
    """Compute a 216-D reflection- and gamma-invariant ``|DCT|`` ``int8`` descriptor.

    Invariant to:
    - Monotonic intensity transforms (gamma, contrast, brightness) via rank-norm.
    - Horizontal flip, vertical flip, and 180-degree rotation via ``|DCT-II|``.

    Returns shape ``(216,)`` ``int8`` L2-quantized vector.
    """
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Canonical strip grid: 32 rows x 96 cols preserves horizontal band detail.
    resized = cv.resize(gray, (96, 32), interpolation=cv.INTER_AREA)
    ranked = rank_normalize_gray(resized)
    dct = cv.dct(ranked)
    mag = np.abs(dct[:12, :18]).astype(np.float32)
    mag[0, 0] = 0.0  # Remove DC component (already ~0 for zero-mean rank-norm)
    # Log-compress magnitude so mid-frequency band geometry & grain balance low freqs,
    # then zero-center so unrelated blots decorrelate instead of clustering in +orthant.
    feat = np.log1p(mag * 6.0).ravel()
    # Subtract per-frequency radial expectation (smooth power-law baseline) via simple
    # row/column mean centering of the 12x18 log-magnitude spectrum (still 100% invariant!).
    grid = feat.reshape(12, 18)
    grid = grid - grid.mean(axis=1, keepdims=True) - grid.mean(axis=0, keepdims=True) + grid.mean()
    vec = grid.ravel()
    if vec.shape != (BLOT_DCT_DIM,):
        raise ValueError(f"Expected {BLOT_DCT_DIM}-D blot DCT descriptor, got {vec.shape}")
    return quantize_l2_int8(vec)


# ---------------------------------------------------------------------------
# Pluggable Visual Embedder (SSCD ONNX INT8 + Multi-Scale DCT/Color fallback)
# ---------------------------------------------------------------------------


class MultiScaleDctColorEmbedder:
    """Deterministic lightweight 512-D ``int8`` fallback embedder.

    Combines orientation-preserving contrast-normalized global 2D DCT (256-D),
    4x4 local spatial-tile DCT (192-D), and 2x2 quadrant gradient-orientation +
    chrominance descriptors (64-D). Orientation-sensitive (for D4 asymmetric
    querying) and invariant to brightness/contrast shifts.
    """

    embedder_version: str = DCT_FALLBACK_EMBEDDER_VERSION
    dim: int = EMBED_DIM

    @staticmethod
    def _embed_one_float(bgr: np.ndarray) -> np.ndarray:
        if bgr.ndim == 2:
            bgr = cv.cvtColor(bgr, cv.COLOR_GRAY2BGR)
        elif bgr.shape[2] == 4:
            bgr = cv.cvtColor(bgr, cv.COLOR_BGRA2BGR)

        small = cv.resize(bgr, (128, 128), interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        # Robust contrast normalization for brightness/gamma invariance.
        low, high = np.percentile(gray, (1.0, 99.0))
        if high > low + 1e-3:
            norm_u8 = np.clip(
                (gray.astype(np.float32) - float(low)) * (255.0 / float(high - low)),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            norm_u8 = gray.copy()
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(norm_u8)
        lum = clahe.astype(np.float32)
        lum = (lum - float(lum.mean())) / max(float(lum.std()), 1.0)

        # Block 1 (256-D): Global 16x16 signed 2D DCT on 64x64 luminance.
        lum64 = cv.resize(lum, (64, 64), interpolation=cv.INTER_AREA)
        gdct = cv.dct(lum64)[:16, :16].ravel()
        gdct[0] = 0.0
        f1 = np.sign(gdct) * np.sqrt(np.abs(gdct))
        f1_norm = float(np.linalg.norm(f1))
        if f1_norm > 1e-8:
            f1 = f1 / f1_norm

        # Block 2 (192-D): 4x4 spatial grid x 12 low-freq signed DCT coeffs per tile.
        tile_feats: list[np.ndarray] = []
        # Indices inside 4x4 DCT excluding DC (0,0) and the 3 highest corners (2,3),(3,2),(3,3)
        keep_idx = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13], dtype=np.int64)
        for r in range(4):
            for c in range(4):
                tile = lum[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
                t = tile - float(tile.mean())
                tdct = cv.dct(t)[:4, :4].ravel()[keep_idx]
                tile_feats.append(np.sign(tdct) * np.sqrt(np.abs(tdct)))
        f2 = np.concatenate(tile_feats).astype(np.float32)
        f2_norm = float(np.linalg.norm(f2))
        if f2_norm > 1e-8:
            f2 = f2 / f2_norm

        # Block 3 (64-D): 2x2 quadrants x (8 signed gradient orientation bins + 4 spatial
        # Sobel sub-quadrant energy stats + 4 Lab chrominance stats).
        gx = cv.Sobel(lum, cv.CV_32F, 1, 0, ksize=3)
        gy = cv.Sobel(lum, cv.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) + 360.0) % 360.0
        lab = cv.cvtColor(small, cv.COLOR_BGR2LAB).astype(np.float32)
        a_ch = (lab[:, :, 1] - 128.0) / 64.0
        b_ch = (lab[:, :, 2] - 128.0) / 64.0

        quad_feats: list[np.ndarray] = []
        for qr in range(2):
            for qc in range(2):
                rs = slice(qr * 64, (qr + 1) * 64)
                cs = slice(qc * 64, (qc + 1) * 64)
                q_ang = ang[rs, cs].ravel()
                q_mag = mag[rs, cs].ravel()
                hist, _ = np.histogram(q_ang, bins=8, range=(0.0, 360.0), weights=q_mag)
                hist = hist.astype(np.float32)
                h_sum = float(hist.sum())
                if h_sum > 1e-6:
                    hist /= h_sum
                # Subtract uniform baseline so flat orientation bins center at 0.
                hist = hist - 0.125

                sub_mags = [
                    float(mag[qr * 64 + sr * 32 : qr * 64 + (sr + 1) * 32, qc * 64 + sc * 32 : qc * 64 + (sc + 1) * 32].mean())
                    for sr in range(2)
                    for sc in range(2)
                ]
                sm = np.array(sub_mags, dtype=np.float32)
                sm = (sm - float(sm.mean())) / max(float(sm.std()), 0.5)

                qa = a_ch[rs, cs]
                qb = b_ch[rs, cs]
                color = np.array(
                    [float(qa.mean()), float(qa.std()), float(qb.mean()), float(qb.std())],
                    dtype=np.float32,
                ) * 0.25
                quad_feats.append(np.concatenate([hist * 2.0, sm * 0.35, color]))
        f3 = np.concatenate(quad_feats).astype(np.float32)
        f3_norm = float(np.linalg.norm(f3))
        if f3_norm > 1e-8:
            f3 = f3 / f3_norm

        combined = np.concatenate([0.55 * f1, 0.70 * f2, 0.45 * f3]).astype(np.float32)
        if combined.shape != (EMBED_DIM,):
            raise RuntimeError(f"Unexpected fallback embedding dim {combined.shape}")
        return combined

    def embed_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.int8)
        floats = np.stack([self._embed_one_float(im) for im in images], axis=0)
        return quantize_l2_int8(floats)

    def embed(self, image: np.ndarray) -> np.ndarray:
        return quantize_l2_int8(self._embed_one_float(image))


class SscdOnnxEmbedder:
    """Lazy CPU ONNXRuntime backend for SSCD-ResNet50."""

    dim: int = EMBED_DIM

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int = 224,
        num_threads: int = 1,
        max_batch_size: int | None = None,
        embedder_version: str | None = None,
    ):
        self.model_path = Path(model_path)
        if embedder_version is None:
            embedder_version = (
                SSCD_FP32_EMBEDDER_VERSION
                if "fp32" in self.model_path.name.lower()
                else SSCD_EMBEDDER_VERSION
            )
        self.embedder_version = embedder_version
        if max_batch_size is None:
            max_batch_size = int(os.environ.get("SSCD_MAX_BATCH_SIZE", "16"))
        self.max_batch_size = max(1, max_batch_size)
        self.input_size = int(input_size)
        self.num_threads = int(num_threads)
        self._session = None
        self._input_name: str | None = None
        self._dynamic_batch: bool = True

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"SSCD ONNX model not found: {self.model_path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.model_path),
            opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        if inp.shape and isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
            self.input_size = int(inp.shape[-1])
        batch_dim = inp.shape[0] if inp.shape else None
        self._dynamic_batch = not isinstance(batch_dim, int) or batch_dim != 1

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            rgb = cv.cvtColor(image, cv.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            rgb = cv.cvtColor(image, cv.COLOR_BGRA2RGB)
        else:
            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        resized = cv.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv.INTER_AREA
        )
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.transpose(arr, (2, 0, 1))

    def embed_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.int8)
        self._ensure_session()
        assert self._session is not None and self._input_name is not None
        batch_size = self.max_batch_size if self._dynamic_batch else 1
        vectors = np.empty((len(images), self.dim), dtype=np.int8)
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensors = np.stack([self._preprocess(im) for im in batch])
            out = self._session.run(None, {self._input_name: tensors})[0]
            out = np.atleast_2d(out)
            if out.shape != (len(batch), self.dim):
                raise ValueError(f"Expected {len(batch)} × {self.dim} SSCD output, got {out.shape}")
            vectors[start : start + len(batch)] = quantize_l2_int8(out)
        return vectors

    def embed(self, image: np.ndarray) -> np.ndarray:
        return self.embed_batch([image])[0]


class VisualEmbedder:
    """Pluggable Stage-1 visual embedder selecting SSCD ONNX or DCT fallback.

    Always exposes ``embedder_version`` so Parquet shards and ANN indices can
    never silently mix embeddings from incompatible models.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        allow_fallback: bool = True,
        num_threads: int = 1,
    ):
        resolved_path = model_path or os.environ.get("SSCD_ONNX_PATH")
        self._backend: SscdOnnxEmbedder | MultiScaleDctColorEmbedder
        if resolved_path and Path(resolved_path).is_file():
            try:
                import onnxruntime  # noqa: F401

                self._backend = SscdOnnxEmbedder(resolved_path, num_threads=num_threads)
                if not allow_fallback:
                    self._backend._ensure_session()
            except ImportError as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "onnxruntime is required when SSCD model is specified and allow_fallback=False"
                    ) from exc
                self._backend = MultiScaleDctColorEmbedder()
        else:
            if not allow_fallback:
                raise FileNotFoundError(
                    f"SSCD ONNX model not found ({resolved_path!r}) and allow_fallback=False"
                )
            self._backend = MultiScaleDctColorEmbedder()

    @property
    def embedder_version(self) -> str:
        return self._backend.embedder_version

    @property
    def dim(self) -> int:
        return self._backend.dim

    @property
    def is_fallback(self) -> bool:
        return isinstance(self._backend, MultiScaleDctColorEmbedder)

    def embed(self, image: np.ndarray) -> np.ndarray:
        return self._backend.embed(image)

    def embed_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        return self._backend.embed_batch(images)


# ---------------------------------------------------------------------------
# Panel extraction & filtering
# ---------------------------------------------------------------------------


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(union, 1))


def _recursive_gutter_split(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    min_panel: int = 52,
    depth: int = 0,
    max_depth: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a panel box along uniform white or black gutters."""
    if depth >= max_depth:
        return [box]
    parts = v12._split_by_gutters(image, box, min_panel=min_panel)
    if len(parts) <= 1:
        return parts
    out: list[tuple[int, int, int, int]] = []
    for p in parts:
        out.extend(
            _recursive_gutter_split(
                image, p, min_panel=min_panel, depth=depth + 1, max_depth=max_depth
            )
        )
    return out


def _extract_wide_strips(
    image: np.ndarray,
    *,
    min_height: int = 24,
    min_width: int = 72,
    min_aspect: float = DEFAULT_BLOT_MIN_ASPECT,
    max_aspect: float = DEFAULT_BLOT_MAX_ASPECT,
) -> list[tuple[int, int, int, int]]:
    """Extract horizontal blot/gel strips with aspect ratio up to ``10:1``."""
    h, w = image.shape[:2]
    if h < min_height or w < min_width:
        return []
    factor = max(1, int(math.ceil(max(h, w) / 1800)))
    thumb = (
        cv.resize(image, (w // factor, h // factor), interpolation=cv.INTER_AREA)
        if factor > 1
        else image
    )
    ink = cv.bitwise_not(cv.inRange(thumb, (242, 242, 242), (255, 255, 255)))
    opened = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        cx, cy, cw, ch = cv.boundingRect(c)
        bw, bh = cw * factor, ch * factor
        if bh < min_height or bw < min_width:
            continue
        aspect = float(bw) / float(max(bh, 1))
        if not (min_aspect <= aspect <= max_aspect):
            continue
        if cv.contourArea(c) < 0.45 * cw * ch:
            continue
        if cv.mean(ink[cy : cy + ch, cx : cx + cw])[0] < 130:
            continue
        bx = min(w - 1, cx * factor)
        by = min(h - 1, cy * factor)
        bw = min(w - bx, bw)
        bh = min(h - by, bh)
        boxes.append((bx, by, bw, bh))

    # Whole image itself may be a single standalone cropped blot strip.
    whole_aspect = float(w) / float(max(h, 1))
    if not boxes and min_aspect <= whole_aspect <= max_aspect and h >= min_height and w >= min_width:
        boxes.append((0, 0, w, h))
    return boxes


def extract_panels_with_strips(
    image: np.ndarray,
    *,
    min_side: int = 52,
    blot_min_height: int = 24,
    blot_max_aspect: float = DEFAULT_BLOT_MAX_ASPECT,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract standard subpanels (via ``v12.extract_panels``) plus wide blot strips.

    Also applies recursive internal gutter splitting to every returned box so
    dark-gutter fluorescence grids sitting alongside charts are properly split.
    """
    h, w = image.shape[:2]
    std_panels = v12.extract_panels(image, min_side=min_side)
    candidate_boxes: list[tuple[int, int, int, int]] = []
    for box, _ in std_panels:
        sub_boxes = _recursive_gutter_split(image, box, min_panel=min_side)
        candidate_boxes.extend(sub_boxes)

    # Augment with wide blot/gel strips (aspect up to 10:1) missed by v12's 3.2:1 cap.
    strip_boxes = _extract_wide_strips(
        image,
        min_height=blot_min_height,
        max_aspect=blot_max_aspect,
    )
    for sb in strip_boxes:
        if all(_box_iou(sb, existing) < 0.70 for existing in candidate_boxes):
            candidate_boxes.append(sb)

    # Fallback: standalone single-panel image if contours found nothing valid.
    if not candidate_boxes and min(h, w) >= blot_min_height:
        aspect = float(max(w, h)) / float(max(min(w, h), 1))
        if (min(w, h) >= min_side and aspect <= 3.2) or (
            w > h and DEFAULT_BLOT_MIN_ASPECT <= float(w) / float(h) <= blot_max_aspect
        ):
            candidate_boxes.append((0, 0, w, h))

    # Deduplicate overlapping boxes, keeping deterministic top-left order.
    deduped: list[tuple[int, int, int, int]] = []
    for box in sorted(candidate_boxes, key=lambda b: (b[1], b[0], -b[2] * b[3])):
        if all(_box_iou(box, prev) < 0.85 for prev in deduped):
            deduped.append(box)

    out: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for bx, by, bw, bh in deduped:
        crop = image[by : by + bh, bx : bx + bw]
        if crop.size > 0:
            out.append(((bx, by, bw, bh), crop))
    return out


def classify_panel_modality(crop: np.ndarray, *, is_dark_fl: bool) -> str:
    """Classify panel into ``fluorescence``, ``blot``, ``microscopy``, or ``photo``."""
    h, w = crop.shape[:2]
    aspect = float(w) / float(max(h, 1))
    chroma = float(np.ptp(crop, axis=2).mean()) if crop.ndim == 3 else 0.0
    if is_dark_fl:
        return "fluorescence"
    if aspect >= DEFAULT_BLOT_MIN_ASPECT and chroma <= 25.0:
        return "blot"
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # High local Laplacian energy or monochrome histology/EM -> microscopy; else photo.
    lap_std = float(cv.Laplacian(gray, cv.CV_32F).std())
    if chroma <= 18.0 or lap_std >= 18.0:
        return "microscopy"
    return "photo"


def is_indexable_panel(
    crop: np.ndarray,
    *,
    min_entropy: float = DEFAULT_MIN_ENTROPY,
    max_white_frac: float = DEFAULT_MAX_WHITE_FRAC,
) -> tuple[bool, float, float, bool]:
    """Evaluate panel quality filters.

    Returns ``(keep, entropy, white_frac, is_dark_fl)``.
    Rejects text/flat panels, ``entropy < min_entropy``, ``white_frac > max_white_frac``,
    and bilevel vector art.
    """
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ent = shannon_entropy(gray)
    white_frac = float((gray > 235).mean())
    dark_fl = is_dark_fluorescence_panel(crop)

    if float(gray.std()) < 8.0:
        return False, ent, white_frac, dark_fl
    if white_frac > max_white_frac:
        return False, ent, white_frac, dark_fl
    if ent < min_entropy:
        return False, ent, white_frac, dark_fl
    if v12._is_vector_or_low_entropy_panel(crop):
        return False, ent, white_frac, dark_fl
    return True, ent, white_frac, dark_fl


# ---------------------------------------------------------------------------
# Parquet Schema, Emitter & Reader
# ---------------------------------------------------------------------------


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for Parquet panel shard I/O. "
            "Install batch_scanner/requirements-cross-paper.txt."
        ) from exc
    return pa, pq


def get_panel_arrow_schema():
    """Return the canonical PyArrow schema for Stage-1 panel shards."""
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("panel_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("year", pa.int32()),
            pa.field("journal", pa.string()),
            pa.field("title_norm", pa.string()),
            pa.field("authors_json", pa.string()),
            pa.field("article_type", pa.string()),
            pa.field("figure", pa.string()),
            pa.field("x", pa.int32()),
            pa.field("y", pa.int32()),
            pa.field("w", pa.int32()),
            pa.field("h", pa.int32()),
            pa.field("modality", pa.string()),
            pa.field("channel", pa.string()),
            pa.field("sha256", pa.string()),
            pa.field("phash64", pa.uint64()),
            pa.field("dhash64", pa.uint64()),
            pa.field("entropy", pa.float32()),
            pa.field("white_frac", pa.float32()),
            pa.field("is_dark_fl", pa.bool_()),
            pa.field("embedder_version", pa.string()),
            pa.field("vec_i8", pa.list_(pa.int8(), EMBED_DIM)),
            pa.field("blot_dct_i8", pa.list_(pa.int8(), BLOT_DCT_DIM), nullable=True),
            pa.field("source_path", pa.string()),
        ]
    )


def _load_bgr(image_or_path: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image_or_path, np.ndarray):
        img = image_or_path
        if img.ndim == 2:
            return cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv.cvtColor(img, cv.COLOR_BGRA2BGR)
        return img
    path = Path(image_or_path)
    img = cv.imread(str(path), cv.IMREAD_COLOR)
    if img is None:
        with Image.open(path) as src:
            img = cv.cvtColor(np.asarray(src.convert("RGB")), cv.COLOR_RGB2BGR)
    return img


@dataclass
class ExtractedPanelRecord:
    """In-memory representation of an extracted panel prior to Arrow serialization."""

    panel_id: str
    paper_id: str
    doi: str
    year: int
    journal: str
    title_norm: str
    authors_json: str
    article_type: str
    figure: str
    x: int
    y: int
    w: int
    h: int
    modality: str
    channel: str
    sha256: str
    phash64: int
    dhash64: int
    entropy: float
    white_frac: float
    is_dark_fl: bool
    embedder_version: str
    vec_i8: np.ndarray
    blot_dct_i8: np.ndarray | None
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "paper_id": self.paper_id,
            "doi": self.doi,
            "year": int(self.year),
            "journal": self.journal,
            "title_norm": self.title_norm,
            "authors_json": self.authors_json,
            "article_type": self.article_type,
            "figure": self.figure,
            "x": int(self.x),
            "y": int(self.y),
            "w": int(self.w),
            "h": int(self.h),
            "modality": self.modality,
            "channel": self.channel,
            "sha256": self.sha256,
            "phash64": int(self.phash64),
            "dhash64": int(self.dhash64),
            "entropy": float(self.entropy),
            "white_frac": float(self.white_frac),
            "is_dark_fl": bool(self.is_dark_fl),
            "embedder_version": self.embedder_version,
            "vec_i8": self.vec_i8.astype(np.int8).tolist(),
            "blot_dct_i8": (
                self.blot_dct_i8.astype(np.int8).tolist()
                if self.blot_dct_i8 is not None
                else None
            ),
            "source_path": self.source_path,
        }


def extract_paper_panel_records(
    paper_meta: dict[str, Any],
    images_by_name: dict[str, np.ndarray | str | Path],
    captions_by_name: dict[str, str] | None = None,
    *,
    embedder: VisualEmbedder | None = None,
    min_entropy: float = DEFAULT_MIN_ENTROPY,
    max_white_frac: float = DEFAULT_MAX_WHITE_FRAC,
    source_paths_by_name: dict[str, str] | None = None,
) -> list[ExtractedPanelRecord]:
    """Extract all indexable panel records (including IF channel & blot tracks) for a paper."""
    emb = embedder or VisualEmbedder()
    captions = captions_by_name or {}
    source_paths = source_paths_by_name or {}

    paper_id = str(paper_meta.get("paper_id") or paper_meta.get("pmcid") or "")
    if not paper_id:
        raise ValueError("paper_meta must contain 'paper_id' or 'pmcid'")
    doi = normalize_doi(paper_meta.get("doi"))
    try:
        year = int(paper_meta.get("year") or 0)
    except (TypeError, ValueError):
        year = 0
    journal = str(paper_meta.get("journal") or "")
    title_norm = normalize_title(paper_meta.get("title_norm") or paper_meta.get("title"))
    authors_json = serialize_authors_json(
        paper_meta.get("authors_json")
        if "authors_json" in paper_meta
        else paper_meta.get("authors")
    )
    article_type = str(paper_meta.get("article_type") or "research-article").strip().lower()

    pending_meta: list[dict[str, Any]] = []
    pending_crops: list[np.ndarray] = []

    for fig_name in sorted(images_by_name):
        caption = captions.get(fig_name) or captions.get(Path(fig_name).stem) or ""
        if v12.is_reprint_or_abstract_figure(fig_name, caption):
            continue

        raw_img = images_by_name[fig_name]
        src_path = source_paths.get(fig_name, "")
        if not src_path and isinstance(raw_img, (str, Path)):
            src_path = str(raw_img)
        bgr = _load_bgr(raw_img)
        if bgr is None or bgr.size == 0:
            continue

        for box, crop in extract_panels_with_strips(bgr):
            keep, ent, white_frac, dark_fl = is_indexable_panel(
                crop, min_entropy=min_entropy, max_white_frac=max_white_frac
            )
            if not keep:
                continue

            bx, by, bw, bh = box
            modality = classify_panel_modality(crop, is_dark_fl=dark_fl)
            aspect = float(bw) / float(max(bh, 1))
            blot_vec = (
                extract_blot_dct_int8(crop)
                if (aspect >= DEFAULT_BLOT_MIN_ASPECT and aspect <= DEFAULT_BLOT_MAX_ASPECT)
                else None
            )

            # Primary canonical RGB record.
            pending_meta.append(
                {
                    "panel_id": make_panel_id(paper_id, fig_name, box, "rgb"),
                    "figure": fig_name,
                    "box": box,
                    "modality": modality,
                    "channel": "rgb",
                    "sha256": crop_sha256(crop),
                    "phash64": compute_phash64(crop),
                    "dhash64": compute_dhash64(crop),
                    "entropy": ent,
                    "white_frac": white_frac,
                    "is_dark_fl": dark_fl,
                    "blot_dct_i8": blot_vec,
                    "source_path": src_path,
                }
            )
            pending_crops.append(crop)

            # Cross-channel CLAHE views for dark fluorescence panels.
            if dark_fl:
                for ch_name, ch_bgr in active_fluorescence_channels(crop):
                    pending_meta.append(
                        {
                            "panel_id": make_panel_id(paper_id, fig_name, box, ch_name),
                            "figure": fig_name,
                            "box": box,
                            "modality": "fluorescence",
                            "channel": ch_name,
                            "sha256": crop_sha256(ch_bgr),
                            "phash64": compute_phash64(ch_bgr),
                            "dhash64": compute_dhash64(ch_bgr),
                            "entropy": shannon_entropy(ch_bgr),
                            "white_frac": float((ch_bgr[:, :, 0] > 235).mean()),
                            "is_dark_fl": True,
                            "blot_dct_i8": None,
                            "source_path": src_path,
                        }
                    )
                    pending_crops.append(ch_bgr)

    if not pending_crops:
        return []

    vecs = emb.embed_batch(pending_crops)
    records: list[ExtractedPanelRecord] = []
    for meta, vec in zip(pending_meta, vecs):
        bx, by, bw, bh = meta["box"]
        records.append(
            ExtractedPanelRecord(
                panel_id=meta["panel_id"],
                paper_id=paper_id,
                doi=doi,
                year=year,
                journal=journal,
                title_norm=title_norm,
                authors_json=authors_json,
                article_type=article_type,
                figure=meta["figure"],
                x=bx,
                y=by,
                w=bw,
                h=bh,
                modality=meta["modality"],
                channel=meta["channel"],
                sha256=meta["sha256"],
                phash64=meta["phash64"],
                dhash64=meta["dhash64"],
                entropy=meta["entropy"],
                white_frac=meta["white_frac"],
                is_dark_fl=meta["is_dark_fl"],
                embedder_version=emb.embedder_version,
                vec_i8=vec,
                blot_dct_i8=meta["blot_dct_i8"],
                source_path=meta["source_path"],
            )
        )
    return records


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.strip("/")


class PanelIndexEmitter:
    """Batched Parquet shard writer for Stage-1 panel features.

    Designed for 5-line integration in ``batch_scanner/worker.py``::

        with PanelIndexEmitter(os.environ["BATCH_EMIT_PANEL_INDEX_GCS"]) as emitter:
            emitter.add_paper(paper_meta, images, captions)
    """

    def __init__(
        self,
        output_uri_or_dir: str | Path,
        *,
        embedder: VisualEmbedder | None = None,
        flush_every_papers: int = 50,
        flush_interval_sec: float = 300.0,
        shard_prefix: str = "panels",
        worker_id: str | None = None,
        min_entropy: float = DEFAULT_MIN_ENTROPY,
        max_white_frac: float = DEFAULT_MAX_WHITE_FRAC,
    ):
        self.output = str(output_uri_or_dir)
        self.is_gcs = self.output.startswith("gs://")
        self.embedder = embedder or VisualEmbedder()
        self.flush_every_papers = max(1, int(flush_every_papers))
        self.flush_interval_sec = max(1.0, float(flush_interval_sec))
        self.shard_prefix = shard_prefix
        self.worker_id = worker_id or uuid.uuid4().hex[:8]
        self.min_entropy = float(min_entropy)
        self.max_white_frac = float(max_white_frac)

        self._buffer: list[ExtractedPanelRecord] = []
        self._papers_in_buffer: int = 0
        self._last_flush_ts: float = time.monotonic()
        self._shard_seq: int = 0
        self.total_papers: int = 0
        self.total_panels: int = 0
        self.written_shards: list[str] = []
        self._gcs_bucket = None

    def has_pending(self) -> bool:
        return bool(self._buffer) or self._papers_in_buffer > 0

    def should_flush(self) -> bool:
        if not self.has_pending():
            return False
        return (
            self._papers_in_buffer >= self.flush_every_papers
            or (time.monotonic() - self._last_flush_ts) >= self.flush_interval_sec
        )

    def _get_gcs_bucket(self):
        if self._gcs_bucket is None:
            from google.cloud import storage

            bucket_name, _ = _parse_gcs_uri(self.output)
            self._gcs_bucket = storage.Client().bucket(bucket_name)
        return self._gcs_bucket

    def __enter__(self) -> PanelIndexEmitter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def add_paper(
        self,
        paper_meta: dict[str, Any],
        images_by_name: dict[str, np.ndarray | str | Path],
        captions_by_name: dict[str, str] | None = None,
        *,
        source_paths_by_name: dict[str, str] | None = None,
    ) -> int:
        """Extract panels for one paper, buffer records, and auto-flush on threshold."""
        records = extract_paper_panel_records(
            paper_meta,
            images_by_name,
            captions_by_name,
            embedder=self.embedder,
            min_entropy=self.min_entropy,
            max_white_frac=self.max_white_frac,
            source_paths_by_name=source_paths_by_name,
        )
        self._buffer.extend(records)
        self._papers_in_buffer += 1
        self.total_papers += 1
        self.total_panels += len(records)
        if self.should_flush():
            self.flush()
        return len(records)

    def flush(self) -> str | None:
        """Write buffered records to a zstd-compressed Parquet shard."""
        if not self._buffer:
            self._papers_in_buffer = 0
            return None

        pa, pq = _require_pyarrow()
        base_schema = get_panel_arrow_schema()
        schema = base_schema.with_metadata(
            {
                b"schema_version": SCHEMA_VERSION.encode("utf-8"),
                b"embedder_version": self.embedder.embedder_version.encode("utf-8"),
            }
        )
        rows = [r.to_dict() for r in self._buffer]
        table = pa.Table.from_pylist(rows, schema=schema)

        shard_name = f"{self.shard_prefix}_{self.worker_id}_{self._shard_seq:05d}.parquet"
        self._shard_seq += 1

        if self.is_gcs:
            bucket = self._get_gcs_bucket()
            _, prefix = _parse_gcs_uri(self.output)
            blob_path = f"{prefix}/{shard_name}" if prefix else shard_name
            buf = io.BytesIO()
            pq.write_table(table, buf, compression="zstd")
            bucket.blob(blob_path).upload_from_string(
                buf.getvalue(), content_type="application/octet-stream"
            )
            dest = f"gs://{bucket.name}/{blob_path}"
        else:
            out_dir = Path(self.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            dest_path = out_dir / shard_name
            with tempfile.NamedTemporaryFile(
                dir=out_dir, suffix=".parquet.tmp", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
            try:
                pq.write_table(table, str(tmp_path), compression="zstd")
                os.replace(tmp_path, dest_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            dest = str(dest_path)

        self.written_shards.append(dest)
        self._buffer.clear()
        self._papers_in_buffer = 0
        self._last_flush_ts = time.monotonic()
        return dest

    def close(self) -> list[str]:
        """Flush any remaining buffered rows and return all written shard paths/URIs."""
        self.flush()
        return list(self.written_shards)


def read_parquet_shards(
    uri_or_dir: str | Path | Sequence[str | Path],
    *,
    expected_embedder_version: str | None = None,
    embedder_version_filter: str | None = None,
):
    """Read one or more Parquet panel shards from local paths or ``gs://`` prefixes.

    Strictly validates ``embedder_version`` provenance so shards produced by
    different embedding backends (e.g. ``sscd_disc_mixup_int8_v1`` vs
    ``dct_fallback_v1``) can never mix silently.
    """
    pa, pq = _require_pyarrow()
    tables = []
    seen_versions: set[str] = set()

    def _collect_shard(source) -> None:
        if embedder_version_filter is None:
            table = pq.read_table(source)
        else:
            with pq.ParquetFile(source) as shard:
                meta = shard.schema_arrow.metadata or {}
                if meta.get(b"embedder_version") != embedder_version_filter.encode():
                    return
                table = shard.read()
        meta = table.schema.metadata or {}
        if b"embedder_version" in meta:
            seen_versions.add(meta[b"embedder_version"].decode("utf-8"))
        if "embedder_version" in table.column_names and table.num_rows > 0:
            col_versions = {
                str(v)
                for v in table.column("embedder_version").to_pylist()
                if v is not None
            }
            seen_versions.update(col_versions)
        tables.append(table)

    sources: Iterable[str | Path] = (
        [uri_or_dir] if isinstance(uri_or_dir, (str, Path)) else uri_or_dir
    )
    for src in sources:
        s = str(src)
        if s.startswith("gs://"):
            from google.cloud import storage

            bucket_name, prefix = _parse_gcs_uri(s)
            client = storage.Client()
            bucket = client.bucket(bucket_name)
            if prefix.endswith(".parquet"):
                blobs = [bucket.blob(prefix)]
            else:
                list_prefix = f"{prefix}/" if prefix else ""
                blobs = sorted(
                    (
                        b
                        for b in client.list_blobs(bucket_name, prefix=list_prefix)
                        if b.name.endswith(".parquet")
                    ),
                    key=lambda b: b.name,
                )
            for blob in blobs:
                if embedder_version_filter is None:
                    _collect_shard(pa.BufferReader(blob.download_as_bytes()))
                else:
                    with blob.open("rb") as stream:
                        _collect_shard(stream)
        else:
            p = Path(s)
            if p.is_file():
                _collect_shard(str(p))
            elif p.is_dir():
                for shard in sorted(p.rglob("*.parquet")):
                    _collect_shard(str(shard))
            else:
                raise FileNotFoundError(f"Parquet shard path not found: {p}")

    if len(seen_versions) > 1:
        raise ValueError(
            f"Mixed embedder_version across Parquet shards: {sorted(seen_versions)}"
        )
    if expected_embedder_version is not None and seen_versions:
        actual = next(iter(seen_versions))
        if actual != expected_embedder_version:
            raise ValueError(
                f"Embedder version mismatch: expected {expected_embedder_version!r}, "
                f"found {actual!r}"
            )

    if not tables:
        schema = get_panel_arrow_schema()
        if expected_embedder_version:
            schema = schema.with_metadata(
                {
                    b"schema_version": SCHEMA_VERSION.encode("utf-8"),
                    b"embedder_version": expected_embedder_version.encode("utf-8"),
                }
            )
        return pa.Table.from_pylist([], schema=schema)

    combined = pa.concat_tables(tables, promote_options="default")
    if seen_versions:
        ver = next(iter(seen_versions))
        meta = dict(combined.schema.metadata or {})
        meta[b"embedder_version"] = ver.encode("utf-8")
        meta.setdefault(b"schema_version", SCHEMA_VERSION.encode("utf-8"))
        combined = combined.replace_schema_metadata(meta)
    return combined
