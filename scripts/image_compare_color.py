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

import base64
from typing import Any

import cv2
import numpy as np

MIN_RMS_DIFFERENCE = 0.025
# The fit must remove at least this much RMS error and explain at least this share of A's variance.
MIN_RMS_IMPROVEMENT = 0.012
HUBER_DELTA = 0.08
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


def _warp(img_a, img_b, matrix):
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    warp = cv2.warpPerspective if matrix.shape == (3, 3) else cv2.warpAffine
    warped = warp(img_b, matrix, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = warp(np.full((bh, bw), 255, np.uint8), matrix, (aw, ah), flags=cv2.INTER_NEAREST) > 127
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return warped, mask


def _interior(mask):
    return cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def _bright_overlay_mask(a, b, region):
    if not region.any() or not any(
        cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), region.astype(np.uint8))[0] < 0.45 * 255
        for img in (a, b)
    ):
        return np.zeros_like(region)
    bright = np.zeros_like(region, dtype=np.uint8)
    for img in (a, b):
        bright |= cv2.inRange(img, (230, 230, 230), (255, 255, 255))
    raw = bright > 0
    if raw.any() and (raw & region).sum() < 0.15 * region.sum():
        k = min(19, max(9, (min(a.shape[:2]) // 55) | 1))
        dilated = cv2.dilate(bright, np.ones((k, k), np.uint8)) > 0
        if (dilated & region).sum() < 0.25 * region.sum():
            return dilated
    return raw


def _fit_mask(a, b, mask):
    region = _interior(mask)
    if region.sum() < MIN_PIXELS:
        return np.zeros_like(region)
    region &= ~_bright_overlay_mask(a, b, region)
    if region.any():
        difference = cv2.absdiff(a, b).max(axis=2)
        values = difference[region]
        median, tail = np.percentile(values, [50, 95])
        threshold = max(2 * HUBER_DELTA * 255, tail, median + 3 * np.median(np.abs(values - median)))
        region &= difference <= threshold
    return region


def _sample_overlap(img_a, warped, mask):
    indices = np.flatnonzero(mask)
    if len(indices) < MIN_PIXELS:
        return None
    if len(indices) > MAX_SAMPLES:
        indices = np.random.default_rng(0).choice(indices, MAX_SAMPLES, replace=False)
    a, b = (img.reshape(-1, 3)[indices, ::-1] / 255.0 for img in (img_a, warped))
    return a, b


def _rms(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def _huber_weights(residual):
    return HUBER_DELTA / np.maximum(HUBER_DELTA, np.abs(residual))


def _robust_fit(design, target, ridge=0.0):
    def solve(x, y):
        if ridge:
            penalty = np.diag([ridge, ridge, ridge, 0.0])
            return np.linalg.solve(x.T @ x + penalty, x.T @ y)
        return np.linalg.lstsq(x, y, rcond=None)[0]

    coef = solve(design, target)
    for _ in range(2):
        residual = design @ coef - target
        if residual.ndim == 2:
            residual = np.max(np.abs(residual), axis=1)
        weights = np.sqrt(_huber_weights(residual))
        if weights.min() == 1:
            break
        coef = solve(design * weights[:, None], target * weights if target.ndim == 1 else target * weights[:, None])
    return coef


def _fit_shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a_c ≈ g·b_c + o for all channels → 3×4 matrix [W | offset]."""
    x = b.reshape(-1)
    y = a.reshape(-1)
    design = np.stack([x, np.ones_like(x)], axis=1)
    g, o = _robust_fit(design, y)
    out = np.zeros((3, 4))
    out[range(3), range(3)] = g
    out[:, 3] = o
    return out


def _fit_per_channel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros((3, 4))
    for c in range(3):
        design = np.stack([b[:, c], np.ones(len(b))], axis=1)
        g, o = _robust_fit(design, a[:, c])
        out[c, c] = g
        out[c, 3] = o
    return out


def _fit_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    design = np.concatenate([b, np.ones((len(b), 1))], axis=1)
    # A touch of ridge keeps near-collinear channels (greyscale panels) from producing wild mixes.
    return _robust_fit(design, a, ridge=1e-3 * len(b)).T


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


def _unmix_single_channel(a: np.ndarray, b: np.ndarray, ch: int) -> np.ndarray | None:
    """Estimate a symmetric linear stain-unmixing vector for non-primary fluorescence LUTs.

    When differing stains use non-primary RGB colors (e.g. sky-blue DAPI or magenta),
    they bleed into the shared RGB channel. Subtracting ``w1 * o1 + w2 * o2`` identically
    from both panels removes that bleed without touching the shared stain.
    """
    from scipy.optimize import minimize

    others = [i for i in range(3) if i != ch]
    ac, bc = a[:, ch], b[:, ch]
    ao1, ao2 = a[:, others[0]], a[:, others[1]]
    bo1, bo2 = b[:, others[0]], b[:, others[1]]
    sa0, sb0 = float(ac.std()), float(bc.std())
    if min(sa0, sb0) < 0.03:
        return None
    corr0 = float(np.corrcoef(ac, bc)[0, 1])

    def norm_rms(x: np.ndarray, y: np.ndarray) -> float:
        sx, sy = float(x.std()), float(y.std())
        if sx < 0.02 or sy < 0.02:
            return 1e6
        c = float(np.mean((x - x.mean()) * (y - y.mean()))) / (sx * sy)
        return float(np.sqrt(max(0.0, 1.0 - c * c)))

    raw_nrms = norm_rms(ac, bc)

    def objective(params: np.ndarray) -> float:
        w1, w2 = float(params[0]), float(params[1])
        ua = np.clip(ac - w1 * ao1 - w2 * ao2, 0.0, 1.0)
        ub = np.clip(bc - w1 * bo1 - w2 * bo2, 0.0, 1.0)
        if ua.std() < 0.55 * sa0 or ub.std() < 0.55 * sb0:
            return 1e6
        return norm_rms(ua, ub)

    res = minimize(objective, np.array([0.2, 0.2]), bounds=[(0.0, 0.85), (0.0, 0.85)], method="L-BFGS-B")
    if not res.success:
        return None
    w1, w2 = float(res.x[0]), float(res.x[1])
    if max(w1, w2) < 0.08:
        return None
    ua = np.clip(ac - w1 * ao1 - w2 * ao2, 0.0, 1.0)
    ub = np.clip(bc - w1 * bo1 - w2 * bo2, 0.0, 1.0)
    if ua.std() < 0.55 * sa0 or ub.std() < 0.55 * sb0:
        return None
    corr1 = float(np.corrcoef(ua, ub)[0, 1])
    new_nrms = norm_rms(ua, ub)
    if corr1 < corr0 + 0.04 or new_nrms > 0.85 * raw_nrms:
        return None
    peak = max(float(np.percentile(ua, 99.5)), float(np.percentile(ub, 99.5)), 0.15)
    gain = min(2.0, 0.92 / peak)
    row = np.zeros(3)
    row[ch] = gain
    row[others[0]] = -gain * w1
    row[others[1]] = -gain * w2
    model = np.zeros((3, 4))
    model[ch, :3] = row
    return model


def _isolate(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, str, int | None] | None:
    for pixels in (a, b):
        luminance = pixels @ [0.2126, 0.7152, 0.0722]
        if luminance.mean() > 0.45 or np.median(luminance) >= 0.35:
            return None
    names = np.array(["red", "green", "blue"])
    sa, sb = a.std(axis=0), b.std(axis=0)
    covariance = ((a - a.mean(axis=0)) * (b - b.mean(axis=0))).mean(axis=0)
    correlation = np.divide(covariance, sa * sb, out=np.zeros(3), where=sa * sb > 0)
    shared = (correlation >= 0.72) & (np.minimum(sa, sb) >= 0.03)
    rms = np.sqrt(np.mean((a - b) ** 2, axis=0))
    different = (correlation <= 0.58) & (np.maximum(sa, sb) >= 0.035) & (rms >= 0.035)
    if not shared.any():
        strongly_diff = (correlation <= 0.30) & (np.maximum(sa, sb) >= 0.035) & (rms >= 0.035)
        if strongly_diff.any():
            shared = (correlation >= 0.68) & (np.minimum(sa, sb) >= 0.03) & ~strongly_diff
            different = strongly_diff
    if shared.any() and different.any():
        model = np.zeros((3, 4))
        ch = None
        if shared.sum() == 1:
            ch = int(np.flatnonzero(shared)[0])
            model[ch, ch] = 1.0
            note = f"Isolate shared {names[ch]} channel"
        else:
            model[:, :3] = np.diag(shared)
            note = f"Hide differing {names[different][0]} channel (compare shared {' + '.join(names[shared])})"
        return model, model, note, ch

    if shared.any():
        return None
    # Cross-channel single-stain match (e.g. panel A green vs panel B red + blue DAPI)
    best = (0.72, -1, -1)
    for ca in range(3):
        if sa[ca] < 0.03:
            continue
        for cb in range(3):
            if ca == cb or sb[cb] < 0.03:
                continue
            r = float(np.mean((a[:, ca] - a[:, ca].mean()) * (b[:, cb] - b[:, cb].mean())) / (sa[ca] * sb[cb]))
            if r > best[0]:
                best = (r, ca, cb)
    if best[1] < 0:
        return None
    _, ca, cb = best
    model_a = np.zeros((3, 4))
    model_b = np.zeros((3, 4))
    model_a[ca, ca] = 1.0
    model_b[ca, cb] = 1.0
    note = f"Isolate shared stain (panel A {names[ca]} vs panel B {names[cb]})"
    return model_a, model_b, note, None


def _fit_gamma(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.optimize import least_squares

    def residual(params, x, y, weights):
        amp, exp, off = params
        return weights * (amp * x**exp + off - y)

    curves = np.tile([1.0, 1.0, 0.0], (3, 1))
    for c in range(3):
        if b[:, c].std() < 0.02:
            continue
        levels = np.rint(b[:, c] * 255).astype(int)
        weights = np.ones(len(levels))
        for _ in range(2):
            counts = np.bincount(levels, weights, minlength=256)
            used = counts > 0
            x, y = (np.bincount(levels, weights * values, minlength=256)[used] / counts[used]
                    for values in (b[:, c], a[:, c]))
            fit = least_squares(residual, curves[c], args=(x, y, np.sqrt(counts[used])),
                                bounds=([0.05, 0.25, -0.5], [6, 4, 0.5]))
            if not fit.success:
                break
            curves[c] = fit.x.round(6)
            weights = _huber_weights(residual(curves[c], b[:, c], a[:, c], 1))
    amp, exp, off = curves.T
    return curves, np.clip(amp * b**exp + off, 0, 1)


def _fit_table(a, b):
    curves = {}
    corrected = np.empty_like(b)
    penalty = np.diff(np.eye(16), n=2, axis=0)
    for c, name in enumerate("rgb"):
        if b[:, c].std() < 1e-6 and a[:, c].std() < 1e-6:
            curves[name] = [0.0] * 16
            corrected[:, c] = 0.0
            continue
        x = b[:, c] * 15
        lo = np.minimum(x.astype(int), 14)
        t = x - lo

        def bins(weights, lo=lo):
            return np.bincount(lo, weights, minlength=15)

        weights = np.ones_like(t)
        for _ in range(2):
            diag = np.r_[bins(weights*(1-t)**2), 0] + np.r_[0, bins(weights*t*t)]
            cross = bins(weights*t*(1-t))
            gram = np.diag(diag) + np.diag(cross, 1) + np.diag(cross, -1)
            y = weights * a[:, c]
            rhs = np.r_[bins((1-t)*y), 0] + np.r_[0, bins(t*y)]
            knots = np.linalg.solve(gram + len(x)*0.0002*(penalty.T @ penalty) + 1e-7*np.eye(16), rhs)
            knots = knots.clip(0, 1).round(6)
            corrected[:, c] = knots[lo]*(1-t) + knots[lo+1]*t
            weights = _huber_weights(corrected[:, c] - a[:, c])
        slopes = np.diff(knots)
        signs = np.sign(slopes[np.abs(slopes) > 0.01])
        if np.count_nonzero(np.diff(signs)) > 2 or np.abs(slopes).sum() > 2.1:
            return None
        curves[name] = knots.tolist()
    return curves, corrected


def _tone(a: np.ndarray, b: np.ndarray, *, isolated: bool, nonlinear: bool) -> dict[str, Any] | None:
    active = (a.std(axis=0) > 1e-6) | (b.std(axis=0) > 1e-6) if isolated else np.ones(3, dtype=bool)
    if not active.any():
        return None
    before = _rms(a[:, active], b[:, active])
    if before < (0.01 if isolated else MIN_RMS_DIFFERENCE) or b[:, active].std() < 0.02 or a[:, active].std() < 0.02:
        return None

    shared = _fit_shared(a[:, active], b[:, active])
    shared[~active] = 0
    per_ch = _fit_per_channel(a, b)
    per_ch[~active] = 0
    full = _fit_full(a, b)
    full[~active] = 0
    full[:, :3][:, ~active] = 0
    candidates = [("shared", shared), ("channel", per_ch), ("full", full)]
    errors = [_rms(a[:, active], _apply(m, b)[:, active]) for _, m in candidates]
    best_error = min(errors)
    for (name, model), error in zip(candidates, errors):
        if error <= max(best_error * SIMPLER_TOLERANCE, best_error + 0.005):
            break
    note = _describe(name, model)
    linear_model = model
    gamma = None
    response = model[:, :3]
    if nonlinear and best_error > 0.005:
        for base in [np.eye(3, 4), *(m for _, m in candidates)]:
            linear = _apply(base, b)
            curves, corrected = _fit_gamma(a, linear)
            score = _rms(a[:, active], corrected[:, active])
            if score < error and score < best_error * 0.995:
                model, error = base, score
                gain = corrected.std(axis=0) / np.maximum(linear.std(axis=0), 1e-8)
                response = gain[:, None] * base[:, :3]
                gamma = dict(zip("rgb", curves.tolist()))
                note = "contrast & gamma matched"
    table = None
    baseline = min(error, best_error)
    gamma_clamped = bool(gamma and any(c[1] <= 0.26 or c[1] >= 3.95 for c in gamma.values()))
    if nonlinear and baseline > 0.025:
        bases = [np.eye(3, 4), linear_model, candidates[1][1], model]
        if not isolated:
            for weights in ([0.213, 0.715, 0.072], [0.45, 0.1, -0.45]):
                signal = b @ weights
                low, high = np.percentile(signal, [0.1, 99.9])
                if high - low > 0.15:
                    bases.append(np.tile(np.r_[weights, -low] / (high - low), (3, 1)))
        min_gain = 0.003 if gamma_clamped else max(0.015, 0.12 * baseline)
        for base in bases:
            linear = _apply(base, b)
            fit = _fit_table(a, linear)
            if fit is None:
                continue
            knots, corrected = fit
            score = _rms(a[:, active], corrected[:, active])
            if score >= error or baseline - score < min_gain:
                continue
            gain = corrected.std(axis=0) / np.maximum(linear.std(axis=0), 1e-8)
            response = gain[:, None] * base[:, :3]
            model, error, table, gamma = base, score, knots, None
            note = "tone curves matched"
    variance = float(a[:, active].var(axis=0).mean())
    r2 = 1.0 - error**2 / variance if variance else 0.0
    if before - error < (0.0005 if isolated else MIN_RMS_IMPROVEMENT) or r2 < MIN_R2:
        return None
    if np.abs(model).max() > MAX_COEFFICIENT:
        return None
    for c in range(3):
        if b[:, c].std() >= MIN_SIGNAL_STD and np.linalg.norm(response[:, c]) < MIN_CHANNEL_RESPONSE:
            return None
    result = {"fe_color_matrix": _fe_matrix(model), "note": note}
    if table:
        result["table"] = table
    if gamma:
        result["gamma"] = gamma
    return result


def _detail(img):
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2GRAY)
    return gray - cv2.GaussianBlur(gray, (0, 0), 2)


def _project(img, steps, side="a"):
    if sc := steps.get("shared_channels"):
        key = "fe_color_matrix_b" if side == "b" else "fe_color_matrix_a"
        matrix = np.reshape(sc[key], (4, 5))[:3, :3][::-1, ::-1]
        return cv2.transform(img, matrix)
    return img


def _blur_match(a, b, region):
    count = region.sum()
    if count < MIN_PIXELS:
        return None
    da, db = (_detail(img)[region] for img in (a, b))
    sa, sb = da.std(), db.std()
    if min(sa, sb) == 0 or max(sa, sb) < 1.18 * min(sa, sb):
        return None
    target, sharp, soft, reference = ("a", a, b, db) if sa > sb else ("b", b, a, da)
    valid = region.astype(np.uint8)

    active_ch = max(1, sum(1 for c in range(3) if a[:, :, c][region].any() or b[:, :, c][region].any()))

    def rms(img):
        return cv2.norm(img, soft, cv2.NORM_L2, valid) / (255 * np.sqrt(active_ch * count))

    before = rms(sharp)

    def score(i):
        return rms(cv2.GaussianBlur(sharp, (0, 0), i / 10)), i

    _, coarse = min(map(score, [4, *range(6, 61, 6)]))
    error, best = min(map(score, range(max(4, coarse-5), min(61, coarse+6))))
    sigma = best / 10
    if before - error < max(0.006, 0.08 * before):
        return None
    blurred = cv2.GaussianBlur(sharp, (0, 0), sigma)
    detail = _detail(blurred)[region]
    if not detail.std() or np.corrcoef(detail, reference)[0, 1] < np.corrcoef(da, db)[0, 1] + 0.012:
        return None
    other = "B" if target == "a" else "A"
    return {"target": target, "sigma": sigma,
            "note": f"Soften panel {target.upper()} (σ = {sigma:g} px) to match panel {other}'s blur"}


def estimate_blur_match(img_a, img_b, matrix, *, homography=None):
    transform = np.asarray(matrix) if homography is None else np.reshape(homography, (3, 3))
    warped, mask = _warp(img_a, img_b, transform)
    region = _fit_mask(img_a, warped, mask)
    blur = _blur_match(img_a, warped, region)
    if blur and _improves(img_a, warped, mask, region, {}, {"blur_match": blur}):
        return blur
    return None


def _remap(img, grid):
    h, w = img.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    field = np.stack([grid[k] for k in ("dx", "dy")], axis=-1).astype(np.float32)
    field = field.reshape(grid["grid_h"], grid["grid_w"], 2)
    flow = cv2.remap(field, x * (field.shape[1]-1) / w, y * (field.shape[0]-1) / h, cv2.INTER_LINEAR)
    return cv2.remap(img, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR)


def estimate_local_warp(img_a, img_b, matrix):
    b, mask = _warp(img_a, img_b, np.asarray(matrix))
    if mask.sum() < MIN_PIXELS:
        return None
    a_gray, b_gray = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (img_a, b))
    b_gray[~mask] = a_gray[~mask]
    flow = cv2.calcOpticalFlowFarneback(a_gray, b_gray, None, 0.5, 5, 23, 5, 7, 1.5, 0)
    flow = cv2.GaussianBlur(flow, (0, 0), 2.0)
    flow[~mask] = 0
    magnitude = np.linalg.norm(flow, axis=2)
    peak = float(magnitude.max())
    active = magnitude >= 1.5
    if not (2 <= peak <= 28 and np.median(magnitude[mask]) < 0.7
            and 100 <= active.sum() < 0.45 * mask.sum()):
        return None
    h, w = mask.shape
    gx, gy = np.meshgrid(np.linspace(0, w, 10, dtype=np.float32), np.linspace(0, h, 10, dtype=np.float32))
    sampled = cv2.remap(flow, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grid = {"grid_w": 10, "grid_h": 10, "peak_px": round(peak, 2),
            "note": f"Undo local warp (up to {peak:.0f} px shift) on panel B"}
    for k, values in zip(("dx", "dy"), sampled.transpose(2, 0, 1)):
        grid[k] = values.ravel().astype(float).round(2).tolist()
    corrected = _remap(b, grid)
    active &= _remap(mask.astype(np.uint8), grid) > 0
    ref = _detail(img_a)[active]
    if ref.size < 100 or ref.std() == 0:
        return None

    def correlation(img):
        signal = _detail(img)[active]
        return np.corrcoef(ref, signal)[0, 1] if signal.std() else 0

    return grid if correlation(b) < 0.55 and correlation(corrected) >= 0.80 else None


def _soften(a, b, blur):
    if not blur:
        return a, b
    if blur["target"] == "a":
        return cv2.GaussianBlur(a, (0, 0), blur["sigma"]), b
    return a, cv2.GaussianBlur(b, (0, 0), blur["sigma"])


def estimate_diff_boxes(
    img_a: np.ndarray, warped: np.ndarray, mask: np.ndarray, steps: dict[str, Any],
    *, matrix: np.ndarray | None = None, b_shape: tuple[int, int] | None = None, local_warp: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Detect localized edited/replaced regions over a tightly matching shared field."""
    overlap_px = int(mask.sum())
    if overlap_px < MIN_PIXELS * 4:
        return None
    err_vals = _overlap_errors(steps, img_a, warped, mask, matrix=matrix, b_shape=b_shape, local_warp=local_warp)
    overlay = _bright_overlay_mask(img_a, warped, _interior(mask))
    eval_mask = mask & ~overlay
    if eval_mask.sum() < MIN_PIXELS * 4:
        eval_mask = mask
    keep = eval_mask[mask]
    eval_vals = err_vals[keep]
    bg_cut = float(np.percentile(eval_vals, 75))
    bg_rms = float(np.sqrt(max(eval_vals[eval_vals <= bg_cut].mean(), 0.0)))
    total_se = float(eval_vals.sum())
    if bg_rms > 0.045 or total_se <= 1e-8 or float(np.sqrt(eval_vals.mean())) < max(0.045, 2.0 * bg_rms):
        return None

    h, w = img_a.shape[:2]
    err_map = np.zeros((h, w), dtype=np.float32)
    err_map[eval_mask] = np.sqrt(np.maximum(eval_vals, 0.0)).astype(np.float32)
    sigma = max(2.0, min(h, w) / 140.0)
    smooth = cv2.GaussianBlur(err_map, (0, 0), sigma)
    thr = max(0.16, 4.5 * bg_rms)
    hot = ((smooth >= thr) & eval_mask).astype(np.uint8)
    k = max(5, int(min(h, w) // 45) | 1)
    closed = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    min_area = max(250, int(0.004 * overlap_px))
    max_area = int(0.35 * overlap_px)
    cands: list[tuple[float, int, int, int, int, int]] = []
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        comp_mask = labels == idx
        comp_se = float((err_map[comp_mask] ** 2).sum())
        comp_rms = float(np.sqrt(comp_se / max(area, 1)))
        if comp_rms < max(0.18, 4.5 * bg_rms):
            continue
        cands.append((comp_se, area, bx, by, bw, bh))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0], reverse=True)
    picked = cands[:4]
    covered_se = sum(c[0] for c in picked)
    covered_area = sum(c[1] for c in picked)
    if covered_se < 0.55 * total_se or covered_area > 0.40 * overlap_px:
        return None

    pad = max(4, min(12, min(h, w) // 80))
    rects: list[list[int]] = []
    for _, _, bx, by, bw, bh in picked:
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w, bx + bw + pad)
        y1 = min(h, by + bh + pad)
        rects.append([x0, y0, x1, y1])
    # Merge overlapping padded boxes
    merged: list[list[int]] = []
    for r in rects:
        for m in merged:
            if not (r[2] < m[0] or r[0] > m[2] or r[3] < m[1] or r[1] > m[3]):
                m[0], m[1] = min(m[0], r[0]), min(m[1], r[1])
                m[2], m[3] = max(m[2], r[2]), max(m[3], r[3])
                break
        else:
            merged.append(r)
    boxes = []
    for idx, (x0, y0, x1, y1) in enumerate(merged[:4], start=1):
        bw, bh = x1 - x0, y1 - y0
        if bw > 0 and bh > 0:
            label = "Differing area" if len(merged) == 1 else f"Differing area {idx}"
            boxes.append({"x": int(x0), "y": int(y0), "w": int(bw), "h": int(bh), "label": label})
    return boxes or None


def estimate_edit_mask(
    img_a: np.ndarray, warped: np.ndarray, mask: np.ndarray, steps: dict[str, Any],
    *, matrix: np.ndarray | None = None, b_shape: tuple[int, int] | None = None, local_warp: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Detect major organic/clone-stamp modifications over a pixel-identical shared base."""
    overlap_px = int(mask.sum())
    if overlap_px < MIN_PIXELS * 4:
        return None
    err_vals = _overlap_errors(steps, img_a, warped, mask, matrix=matrix, b_shape=b_shape, local_warp=local_warp)
    overlay = _bright_overlay_mask(img_a, warped, _interior(mask))
    eval_mask = mask & ~overlay
    if eval_mask.sum() < MIN_PIXELS * 4:
        eval_mask = mask
    eval_px = int(eval_mask.sum())
    if eval_px < MIN_PIXELS * 4:
        return None

    h, w = img_a.shape[:2]
    err_map = np.zeros((h, w), dtype=np.float32)
    err_map[mask] = np.sqrt(np.maximum(err_vals, 0.0)).astype(np.float32)
    sigma = max(2.0, min(h, w) / 180.0)
    eval_f = eval_mask.astype(np.float32)
    norm_w = cv2.GaussianBlur(eval_f, (0, 0), sigma)
    smooth = np.where(
        norm_w > 1e-4,
        cv2.GaussianBlur(err_map * eval_f, (0, 0), sigma) / np.maximum(norm_w, 1e-4),
        0.0,
    )

    thr = 0.055
    k = max(5, int(min(h, w) // 65) | 1)
    kernel = np.ones((k, k), np.uint8)
    raw_ed = ((smooth > thr) & eval_mask).astype(np.uint8)
    clean_ed = cv2.morphologyEx(raw_ed, cv2.MORPH_CLOSE, kernel)
    clean_ed = cv2.morphologyEx(clean_ed, cv2.MORPH_OPEN, kernel)
    ed_b = (clean_ed > 0) & eval_mask
    un_b = (~ed_b) & eval_mask

    edited_frac = float(ed_b.sum()) / float(eval_px)
    unchanged_frac = float(un_b.sum()) / float(eval_px)
    if not (0.12 <= unchanged_frac <= 0.75 and 0.25 <= edited_frac <= 0.88):
        return None

    num_u, _, stats_u, _ = cv2.connectedComponentsWithStats(un_b.astype(np.uint8), connectivity=8)
    max_un_cc = max((int(stats_u[i, cv2.CC_STAT_AREA]) for i in range(1, num_u)), default=0)
    if max_un_cc < 0.04 * eval_px:
        return None

    un_rms = float(np.sqrt(float((err_map[un_b] ** 2).mean())))
    ed_rms = float(np.sqrt(float((err_map[ed_b] ** 2).mean())))
    if un_rms > 0.045 or ed_rms < 0.14 or ed_rms < 3.5 * max(un_rms, 1e-4):
        return None

    a_soft, b_soft = _soften(img_a, warped, steps.get("blur_match"))
    shading_gain = None
    if (shading := steps.get("shading_match")) and matrix is not None and b_shape is not None:
        gain_map = _shading_map(shading, b_shape[0], b_shape[1], matrix, h, w, local_warp=local_warp)
        shading_gain = gain_map[un_b]
    a_c, b_c = _apply_color_pipeline(steps, a_soft[un_b][:, ::-1] / 255.0, b_soft[un_b][:, ::-1] / 255.0, shading_gain=shading_gain)
    active = _active_channels(steps)
    a_lum = a_c[:, active].mean(axis=1)
    b_lum = b_c[:, active].mean(axis=1)
    if float(a_lum.std()) < 0.01 or float(b_lum.std()) < 0.01:
        return None
    un_corr = float(np.corrcoef(a_lum, b_lum)[0, 1])
    if not np.isfinite(un_corr) or un_corr < 0.80:
        return None

    full_ed = ((smooth > thr) & (norm_w > 0.05)).astype(np.uint8)
    full_ed = cv2.morphologyEx(full_ed, cv2.MORPH_CLOSE, kernel)
    full_ed = cv2.morphologyEx(full_ed, cv2.MORPH_OPEN, kernel)
    if w >= h:
        grid_w = 64
        grid_h = max(16, min(64, int(round(64 * h / float(w)))))
    else:
        grid_h = 64
        grid_w = max(16, min(64, int(round(64 * w / float(h)))))
    small = cv2.resize(full_ed * 255, (grid_w, grid_h), interpolation=cv2.INTER_AREA) >= 128
    packed = np.packbits(small.astype(np.uint8).ravel(), bitorder="big").tobytes()
    bits = base64.b64encode(packed).decode("ascii")
    frac = round(edited_frac, 4)
    pct_ed = int(round(frac * 100))
    pct_un = max(0, 100 - pct_ed)
    return {
        "grid_w": grid_w,
        "grid_h": grid_h,
        "bits": bits,
        "edited_frac": frac,
        "note": f"{pct_ed}% of the image was painted over; {pct_un}% stays pixel-identical",
    }


def _shading_map(shading, bh, bw, matrix, ah, aw, local_warp=None):
    grid = np.asarray(shading["gain"], dtype=np.float32).reshape(shading["grid_h"], shading["grid_w"])
    gx, gy = np.meshgrid(
        np.linspace(0.0, shading["grid_w"] - 1.0, bw, dtype=np.float32),
        np.linspace(0.0, shading["grid_h"] - 1.0, bh, dtype=np.float32),
    )
    native = cv2.remap(grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warp = cv2.warpPerspective if matrix.shape == (3, 3) else cv2.warpAffine
    warped = warp(native, matrix, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if local_warp:
        warped = _remap(warped, local_warp)
    return warped


def _estimate_shading_match(img_a, img_b, warped, mask, region, matrix, color_steps, local_warp=None):
    if region.sum() < MIN_PIXELS * 4:
        return None
    a_img, b_img = _soften(img_a, warped, color_steps.get("blur_match"))
    a_px = a_img[region][:, ::-1] / 255.0
    b_px = b_img[region][:, ::-1] / 255.0
    a_c, b_c = _apply_color_pipeline(color_steps, a_px, b_px)
    active = _active_channels(color_steps)
    before_rms = _rms(a_c[:, active], b_c[:, active])
    if before_rms < 0.035 or b_c[:, active].std() < 0.02:
        return None

    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    ys, xs = np.nonzero(region)
    if len(xs) > MAX_SAMPLES:
        pick = np.random.default_rng(0).choice(len(xs), MAX_SAMPLES, replace=False)
        ys, xs, a_c, b_c = ys[pick], xs[pick], a_c[pick], b_c[pick]

    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    xn = 2.0 * (xs - x0) / (x1 - x0) - 1.0
    yn = 2.0 * (ys - y0) / (y1 - y0) - 1.0
    basis = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])
    design = np.vstack([basis * b_c[:, c : c + 1] for c in range(3)])
    target = np.concatenate([a_c[:, c] for c in range(3)])
    reg = np.eye(basis.shape[1]) * (2e-3 * len(target))
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ target)

    gw, gh = 5, 5
    bx, by = np.meshgrid(np.linspace(0.0, bw - 1.0, gw), np.linspace(0.0, bh - 1.0, gh))
    pts = np.stack([bx.ravel(), by.ravel(), np.ones(gw * gh)], axis=1)
    if matrix.shape == (3, 3):
        proj = pts @ matrix.T
        ax = proj[:, 0] / np.maximum(np.abs(proj[:, 2]), 1e-6)
        ay = proj[:, 1] / np.maximum(np.abs(proj[:, 2]), 1e-6)
    else:
        proj = pts @ matrix.T
        ax, ay = proj[:, 0], proj[:, 1]
    ax = np.clip(ax, x0, x1)
    ay = np.clip(ay, y0, y1)
    gxn = 2.0 * (ax - x0) / (x1 - x0) - 1.0
    gyn = 2.0 * (ay - y0) / (y1 - y0) - 1.0
    gbasis = np.column_stack([np.ones_like(gxn), gxn, gyn, gxn * gxn, gxn * gyn, gyn * gyn])
    gains = np.clip(gbasis @ coef, 0.25, 4.0).round(4)
    if float(gains.max() - gains.min()) < 0.15:
        return None
    shading = {
        "grid_w": gw,
        "grid_h": gh,
        "gain": gains.tolist(),
        "note": "Even out lighting gradient across panel B",
    }
    candidate = color_steps | {"shading_match": shading}
    old_err = _overlap_errors(color_steps, img_a, warped, mask, matrix=matrix, b_shape=(bh, bw), local_warp=local_warp)
    new_err = _overlap_errors(candidate, img_a, warped, mask, matrix=matrix, b_shape=(bh, bw), local_warp=local_warp)
    interior = region[mask]
    old_int = float(np.sqrt(old_err[interior].mean()))
    new_int = float(np.sqrt(new_err[interior].mean()))
    if new_err.mean() > old_err.mean() or old_int - new_int < max(0.006, 0.10 * old_int):
        return None
    return shading


def estimate_photometric_steps(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> dict[str, Any]:
    result = {}
    matrix = np.asarray(matrix, dtype=np.float64)
    warped, mask = _warp(img_a, img_b, matrix)
    if matrix.shape == (2, 3) and (grid := estimate_local_warp(img_a, img_b, matrix)):
        result["local_warp"] = grid
        warped = _remap(warped, grid)
        mask &= _remap(mask.astype(np.uint8), grid) > 0
    clean = _interior(mask) & ~_bright_overlay_mask(img_a, warped, _interior(mask))
    region = _fit_mask(img_a, warped, mask)
    pixels = _sample_overlap(img_a, warped, region)
    if pixels is None:
        return {}
    iso_pixels = _sample_overlap(img_a, warped, clean) if clean.sum() >= MIN_PIXELS else pixels
    color = _color_steps(*pixels, iso_pixels=iso_pixels)
    blur = _blur_match(_project(img_a, color, "a"), _project(warped, color, "b"), region)
    if blur:
        soft_a, soft_b = _soften(img_a, warped, blur)
        softened = _sample_overlap(soft_a, soft_b, region)
        soft_iso = _sample_overlap(soft_a, soft_b, clean) if clean.sum() >= MIN_PIXELS else softened
        combined = _color_steps(*softened, iso_pixels=soft_iso)
        before = _color_rms(color, *pixels)
        after = _color_rms(combined, *softened)
        if before - after >= max(0.006, 0.08 * before):
            candidate = {"blur_match": blur} | combined
            if _improves(img_a, warped, mask, region, color, candidate):
                color = candidate
    if color and not _improves(img_a, warped, mask, region, {}, color):
        color = {}
    if shading := _estimate_shading_match(
        img_a, img_b, warped, mask, region, matrix, color, local_warp=result.get("local_warp")
    ):
        color = color | {"shading_match": shading}
    out = result | color
    if boxes := estimate_diff_boxes(img_a, warped, mask, out, matrix=matrix, b_shape=img_b.shape[:2], local_warp=result.get("local_warp")):
        out["diff_boxes"] = boxes
    elif edit_mask := estimate_edit_mask(img_a, warped, mask, out, matrix=matrix, b_shape=img_b.shape[:2], local_warp=result.get("local_warp")):
        out["edit_mask"] = edit_mask
    return out


def _apply_color_pipeline(align, a, b, shading_gain=None):
    def apply(values, pixels):
        model = np.reshape(values, (4, 5))[:3, [0, 1, 2, 4]]
        return _apply(model, pixels)

    if sc := align.get("shared_channels"):
        a = apply(sc["fe_color_matrix_a"], a)
        b = apply(sc["fe_color_matrix_b"], b)
    if cm := align.get("color_match"):
        b = apply(cm["fe_color_matrix"], b)
        if gamma := cm.get("gamma"):
            amp, exp, off = np.array([gamma[c] for c in "rgb"]).T
            b = np.clip(amp * b**exp + off, 0, 1)
        if table := cm.get("table"):
            for i, c in enumerate("rgb"):
                b[:, i] = np.interp(b[:, i], np.linspace(0, 1, len(table[c])), table[c])
    if shading_gain is not None:
        b = np.clip(b * shading_gain[:, None], 0, 1)
    return a, b


def _active_channels(align) -> np.ndarray:
    if sc := align.get("shared_channels"):
        ma = np.reshape(sc["fe_color_matrix_a"], (4, 5))[:3, [0, 1, 2, 4]]
        mb = np.reshape(sc["fe_color_matrix_b"], (4, 5))[:3, [0, 1, 2, 4]]
        active = (np.abs(ma).sum(axis=1) > 1e-6) | (np.abs(mb).sum(axis=1) > 1e-6)
        if active.any():
            return active
    return np.ones(3, dtype=bool)


def _render_errors(align, a, b, shading_gain=None, *, active=None):
    a, b = _apply_color_pipeline(align, a, b, shading_gain=shading_gain)
    if active is None:
        active = _active_channels(align)
    return np.mean((a[:, active] - b[:, active]) ** 2, axis=1)


def _color_rms(align, a, b):
    return float(np.sqrt(_render_errors(align, a, b).mean()))


def _overlap_errors(align, img_a, warped, mask, *, matrix=None, b_shape=None, local_warp=None, active=None):
    a, b = _soften(img_a, warped, align.get("blur_match"))
    shading_gain = None
    if shading := align.get("shading_match"):
        if matrix is not None and b_shape is not None:
            gain_map = _shading_map(shading, b_shape[0], b_shape[1], matrix, img_a.shape[0], img_a.shape[1], local_warp=local_warp)
            shading_gain = gain_map[mask]
    return _render_errors(align, a[mask][:, ::-1] / 255.0, b[mask][:, ::-1] / 255.0, shading_gain=shading_gain, active=active)


def _improves(img_a, warped, mask, region, before, after):
    all_rgb = np.ones(3, dtype=bool)
    old = _overlap_errors(before, img_a, warped, mask, active=all_rgb)
    new = _overlap_errors(after, img_a, warped, mask, active=all_rgb)
    interior = region[mask]
    if not (new.mean() <= old.mean() and new[interior].mean() < old[interior].mean()):
        return False
    act_after = _active_channels(after)
    if not act_after.all() and _active_channels(before).all():
        old_act = _overlap_errors(before, img_a, warped, mask, active=act_after)
        new_act = _overlap_errors(after, img_a, warped, mask, active=act_after)
        if new_act.mean() > old_act.mean() + 1e-6:
            return False
    return True


def _isolated_steps(a, b, model_a, note, model_b=None):
    model_b = model_a if model_b is None else model_b
    result = {
        "shared_channels": {
            "fe_color_matrix_a": _fe_matrix(model_a),
            "fe_color_matrix_b": _fe_matrix(model_b),
            "note": note,
        }
    }
    if color := _tone(_apply(model_a, a), _apply(model_b, b), isolated=True, nonlinear=True):
        result["color_match"] = color
    return result


def _color_steps(a, b, *, isolation_only=False, iso_pixels=None):
    ia, ib = iso_pixels if iso_pixels is not None else (a, b)
    isolation = _isolate(ia, ib)
    if isolation is None:
        if isolation_only:
            return {}
        color = _tone(a, b, isolated=False, nonlinear=True)
        return {"color_match": color} if color else {}

    model_a, model_b, note, ch = isolation
    axis = _isolated_steps(a, b, model_a, note, model_b=model_b)
    if ch is not None:
        unmixed = _unmix_single_channel(ia, ib, ch)
        if unmixed is not None:
            name = ("red", "green", "blue")[ch]
            candidate = _isolated_steps(a, b, unmixed, f"Unmix shared {name} stain")
            if _color_rms(candidate, a, b) <= _color_rms(axis, a, b):
                return candidate
    return axis


def estimate_color_match(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> dict[str, Any] | None:
    """Return ``{"fe_color_matrix": [20 floats], "note": str}`` or None when no correction is warranted.

    ``img_a``/``img_b`` are BGR uint8 arrays; ``matrix`` is the 2×3 cv2 affine mapping B pixels to A pixels.
    """
    warped, mask = _warp(img_a, img_b, np.asarray(matrix, dtype=np.float64))
    region = _fit_mask(img_a, warped, mask)
    pixels = _sample_overlap(img_a, warped, region)
    if pixels is None:
        return None
    color = _tone(*pixels, isolated=False, nonlinear=False)
    if color and _improves(img_a, warped, mask, region, {}, {"color_match": color}):
        return color
    return None


estimate_photometric_match = estimate_photometric_steps


def refine_subpixel_translation(
    img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray, *, max_shift: float = 2.5, min_rms_gain: float = 0.002
) -> tuple[np.ndarray, tuple[float, float]]:
    unchanged = matrix, (0.0, 0.0)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:, :2])) < 1e-6:
        return unchanged
    warped, mask = _warp(img_a, img_b, matrix)
    region = _fit_mask(img_a, warped, mask)
    samples = _sample_overlap(img_a, warped, region)
    if samples is None:
        return unchanged
    steps = _color_steps(*samples, isolation_only=True)
    target, source = _project(img_a, steps, "a"), _project(warped, steps, "b")

    def _to_ecc(img, reg, high_pass=False):
        g = img.mean(axis=2, dtype=np.float32)
        if high_pass:
            g = g - cv2.GaussianBlur(g, (0, 0), 15)
        vals = g[reg]
        std = float(vals.std())
        if std < 1e-3:
            return g
        return (g - float(vals.mean())) / std

    t_raw = target.mean(axis=2, dtype=np.float32)
    s_raw = source.mean(axis=2, dtype=np.float32)
    tone_mismatch = abs(float(t_raw[region].mean() - s_raw[region].mean())) > 15.0 or (
        max(float(t_raw[region].std()), float(s_raw[region].std()))
        > 1.5 * max(1.0, min(float(t_raw[region].std()), float(s_raw[region].std())))
    )
    if tone_mismatch:
        clean = _interior(mask) & ~_bright_overlay_mask(img_a, warped, _interior(mask))
        if clean.sum() >= MIN_PIXELS:
            region = clean
    template = _to_ecc(source, region, high_pass=True) if tone_mismatch else s_raw
    reference = _to_ecc(target, region, high_pass=True) if tone_mismatch else t_raw
    h, w = img_a.shape[:2]
    corners = np.array([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]])
    identity = np.eye(2, 3, dtype=np.float32)
    best = matrix
    correction = identity
    for motion in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
        if motion == cv2.MOTION_AFFINE:
            residual = cv2.norm(target, source, cv2.NORM_L2, region.astype(np.uint8))
            if residual < 0.025 * 255 * np.sqrt(3 * region.sum()):
                break
        try:
            _, delta = cv2.findTransformECC(
                template, reference,
                correction.copy(), motion,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-5),
                region.astype(np.uint8),
            )
        except cv2.error:
            continue
        if not np.isfinite(delta).all() or np.linalg.norm(delta[:, :2] - identity[:, :2], ord=2) > 0.03:
            continue
        displacements = corners @ (delta - identity)[:, :2].T + delta[:, 2]
        if np.linalg.norm(displacements, axis=1).max() > max_shift:
            continue
        candidate = delta @ np.vstack([matrix, [0, 0, 1]])
        candidate[:, 2] = candidate[:, 2].round(5)
        shifted, valid = _warp(img_a, img_b, candidate)
        common = region & _interior(valid)
        if common.sum() < MIN_PIXELS:
            continue
        proposed = _project(shifted, steps, "b")
        if tone_mismatch:
            ref_n = _to_ecc(target, common, high_pass=True)
            src_n = _to_ecc(source, common, high_pass=True)
            pro_n = _to_ecc(proposed, common, high_pass=True)
            before_c = float(np.corrcoef(ref_n[common], src_n[common])[0, 1])
            after_c = float(np.corrcoef(ref_n[common], pro_n[common])[0, 1])
            if not (np.isfinite(after_c) and after_c > before_c + max(0.01, min_rms_gain * 4)):
                continue
            full = mask & valid & ~_bright_overlay_mask(img_a, shifted, mask & valid)
            if full.sum() >= MIN_PIXELS:
                fc0 = float(np.corrcoef(_to_ecc(target, full, high_pass=True)[full], _to_ecc(source, full, high_pass=True)[full])[0, 1])
                fc1 = float(np.corrcoef(_to_ecc(target, full, high_pass=True)[full], _to_ecc(proposed, full, high_pass=True)[full])[0, 1])
                if fc1 < fc0:
                    continue
        else:
            valid_pixels = common.astype(np.uint8)
            before = cv2.norm(target, source, cv2.NORM_L2, valid_pixels)
            after = cv2.norm(target, proposed, cv2.NORM_L2, valid_pixels)
            gain = (before - after) / (255 * np.sqrt(3 * common.sum()))
            required = min_rms_gain if motion == cv2.MOTION_TRANSLATION else max(0.004, min_rms_gain)
            if gain <= 0 or gain < required:
                continue
            full = (mask & valid & ~_bright_overlay_mask(img_a, shifted, mask & valid)).astype(np.uint8)
            if full.any() and cv2.norm(target, proposed, cv2.NORM_L2, full) > cv2.norm(target, source, cv2.NORM_L2, full):
                continue
        best, correction, source, region = candidate, delta, proposed, common
        template = _to_ecc(source, region, high_pass=True) if tone_mismatch else source.mean(axis=2, dtype=np.float32)
        mask &= valid
    dx, dy = (best[:, 2] - matrix[:, 2]).tolist()
    return best, (dx, dy)


def overlap_metrics(img_a, img_b, original, updated):
    def warp(align):
        matrix = np.asarray(align["matrix"], dtype=float).reshape(3, 2).T
        if "homography" in align:
            matrix = np.reshape(align["homography"], (3, 3))
        warped, mask = _warp(img_a, img_b, matrix)
        if grid := align.get("local_warp"):
            warped = _remap(warped, grid)
            mask &= _remap(mask.astype(np.uint8), grid) > 0
        return warped, mask, matrix

    before, mask, mat0 = warp(original)
    after, valid, mat1 = warp(updated)
    common = mask & valid
    interior = _interior(common)[common]
    count = interior.sum()
    if count < MIN_PIXELS:
        return None
    keep = int(0.95 * count)

    all_rgb = np.ones(3, dtype=bool)

    def measure(align, warped, mat):
        errors = _overlap_errors(
            align, img_a, warped, common, matrix=mat, b_shape=img_b.shape[:2],
            local_warp=align.get("local_warp"), active=all_rgb,
        )
        trimmed = np.partition(errors[interior], keep - 1)[:keep]
        return float(np.sqrt(errors.mean())), float(np.sqrt(trimmed.mean()))

    return measure(original, before, mat0), measure(updated, after, mat1)


def overlap_rms_change(img_a, img_b, original, updated):
    metrics = overlap_metrics(img_a, img_b, original, updated)
    if metrics is None:
        return None
    return metrics[0][0], metrics[1][0]
