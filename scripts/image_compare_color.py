"""Estimate ``align.color_match`` — the photometric correction that makes panel B look like panel A.

Given both panels and the geometric matrix B → A, fit a colour map from B's pixels to A's over the
region they share (sRGB, 0–1). The simplest model that explains the difference wins:

1. one gain + offset shared by all channels  → brightness/contrast (negative gain = inverted polarity)
2. a gain + offset per channel               → colour tone / false-colour tint
3. a full 3×3 mix + offsets                  → channel swap or remap

Nothing is emitted unless the panels genuinely differ in tone (not JPEG noise) and the fitted map
removes most of that difference. The result is a 4×5 SVG ``feColorMatrix`` (row-major, offsets on a
0–1 scale) to be applied to panel B with ``color-interpolation-filters="sRGB"``.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# RMS difference (0–1 scale) below which panels already look alike: ~15/255, well above JPEG noise.
MIN_RMS_DIFFERENCE = 0.06
# The fit must remove at least this much RMS error and explain at least this share of A's variance.
MIN_RMS_IMPROVEMENT = 0.035
MIN_R2 = 0.5
# A simpler model is preferred unless a richer one cuts the residual by more than this factor.
SIMPLER_TOLERANCE = 1.15
MAX_COEFFICIENT = 8.0
# A correction must never erase content: every input channel that carries signal in B must keep at
# least this much of its strength in the output (otherwise "matching" would hide real differences).
MIN_SIGNAL_STD = 0.04
MIN_CHANNEL_RESPONSE = 0.2
MIN_PIXELS = 400
MAX_SAMPLES = 80_000


def _shared_pixels(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """RGB samples (N×3, 0–1) of A and of B warped into A, over their eroded common region."""
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    warped = cv2.warpAffine(img_b, matrix, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpAffine(np.full((bh, bw), 255, np.uint8), matrix, (aw, ah), flags=cv2.INTER_NEAREST) > 127
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(mask.sum()) < MIN_PIXELS:
        return None
    a = img_a[mask][:, ::-1].astype(np.float64) / 255.0  # BGR → RGB
    b = warped[mask][:, ::-1].astype(np.float64) / 255.0
    if len(a) > MAX_SAMPLES:
        idx = np.random.default_rng(0).choice(len(a), MAX_SAMPLES, replace=False)
        a, b = a[idx], b[idx]
    return a, b


def _rms(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def _fit_shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a_c ≈ g·b_c + o for all channels → 3×4 matrix [W | offset]."""
    x = b.reshape(-1)
    y = a.reshape(-1)
    design = np.stack([x, np.ones_like(x)], axis=1)
    (g, o), *_ = np.linalg.lstsq(design, y, rcond=None)
    out = np.zeros((3, 4))
    out[range(3), range(3)] = g
    out[:, 3] = o
    return out


def _fit_per_channel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros((3, 4))
    for c in range(3):
        design = np.stack([b[:, c], np.ones(len(b))], axis=1)
        (g, o), *_ = np.linalg.lstsq(design, a[:, c], rcond=None)
        out[c, c] = g
        out[c, 3] = o
    return out


def _fit_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    design = np.concatenate([b, np.ones((len(b), 1))], axis=1)
    # A touch of ridge keeps near-collinear channels (greyscale panels) from producing wild mixes.
    lam = 1e-3 * len(b)
    gram = design.T @ design + lam * np.diag([1.0, 1.0, 1.0, 0.0])
    coef = np.linalg.solve(gram, design.T @ a)  # 4×3
    return coef.T


def _apply(model: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(b @ model[:, :3].T + model[:, 3], 0.0, 1.0)


def _fe_matrix(model: np.ndarray) -> list[float]:
    rows = [[*model[c, :3], 0.0, model[c, 3]] for c in range(3)] + [[0.0, 0.0, 0.0, 1.0, 0.0]]
    return [round(float(v), 4) + 0.0 for row in rows for v in row]


def _describe(name: str, model: np.ndarray) -> str:
    if name == "shared":
        return "inverted polarity" if model[0, 0] < 0 else "brightness/contrast matched"
    if name == "channel":
        return "inverted polarity" if np.all(np.diag(model[:, :3]) < 0) else "color tone matched"
    diag = np.abs(np.diag(model[:, :3])).sum()
    off = np.abs(model[:, :3]).sum() - diag
    return "color channels remapped" if off > diag * 0.5 else "color tone matched"


def estimate_color_match(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> dict[str, Any] | None:
    """Return ``{"fe_color_matrix": [20 floats], "note": str}`` or None when no correction is warranted.

    ``img_a``/``img_b`` are BGR uint8 arrays; ``matrix`` is the 2×3 cv2 affine mapping B pixels to A pixels.
    """
    pixels = _shared_pixels(img_a, img_b, np.asarray(matrix, dtype=np.float64))
    if pixels is None:
        return None
    a, b = pixels
    before = _rms(a, b)
    # Polarity is invisible to a plain difference when a flat region dominates, so also judge by contrast.
    if before < MIN_RMS_DIFFERENCE or float(b.std()) < 0.02 or float(a.std()) < 0.02:
        return None

    candidates = [("shared", _fit_shared(a, b)), ("channel", _fit_per_channel(a, b)), ("full", _fit_full(a, b))]
    errors = [_rms(a, _apply(m, b)) for _, m in candidates]
    best_error = min(errors)
    for (name, model), error in zip(candidates, errors):
        if error <= max(best_error * SIMPLER_TOLERANCE, best_error + 0.005):
            break
    sst = float(np.sum((a - a.mean(axis=0)) ** 2))
    r2 = 1.0 - float(np.sum((a - _apply(model, b)) ** 2)) / sst if sst > 0 else 0.0
    if before - error < MIN_RMS_IMPROVEMENT or r2 < MIN_R2:
        return None
    if np.abs(model).max() > MAX_COEFFICIENT:
        return None
    for c in range(3):
        if b[:, c].std() >= MIN_SIGNAL_STD and np.linalg.norm(model[:, c]) < MIN_CHANNEL_RESPONSE:
            return None
    return {"fe_color_matrix": _fe_matrix(model), "note": _describe(name, model)}
