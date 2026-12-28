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


def _warp(img_a, img_b, matrix):
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    warp = cv2.warpPerspective if matrix.shape == (3, 3) else cv2.warpAffine
    warped = warp(img_b, matrix, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = warp(np.full((bh, bw), 255, np.uint8), matrix, (aw, ah), flags=cv2.INTER_NEAREST) > 127
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return warped, mask


def _shared_pixels(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """RGB samples (N×3, 0–1) of A and of B warped into A, over their eroded common region."""
    warped, mask = _warp(img_a, img_b, matrix)
    return _sample_overlap(img_a, warped, mask)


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
    model[:, :3] = row
    return model


def _isolate(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, str] | None:
    for pixels in (a, b):
        luminance = pixels @ [0.2126, 0.7152, 0.0722]
        if luminance.mean() > 0.45 or np.median(luminance) >= 0.35:
            return None
    sa, sb = a.std(axis=0), b.std(axis=0)
    covariance = ((a - a.mean(axis=0)) * (b - b.mean(axis=0))).mean(axis=0)
    correlation = np.divide(covariance, sa * sb, out=np.zeros(3), where=sa * sb > 0)
    shared = (correlation >= 0.72) & (np.minimum(sa, sb) >= 0.03)
    rms = np.sqrt(np.mean((a - b) ** 2, axis=0))
    different = (correlation <= 0.58) & (np.maximum(sa, sb) >= 0.035) & (rms >= 0.035)
    if not shared.any() or not different.any():
        return None
    names = np.array(["red", "green", "blue"])
    model = np.zeros((3, 4))
    if shared.sum() == 1:
        ch = int(np.flatnonzero(shared)[0])
        unmixed = _unmix_single_channel(a, b, ch)
        if unmixed is not None:
            return unmixed, f"Unmix shared {names[ch]} stain"
        model[:, :3] = shared
        note = f"Isolate shared {names[ch]} channel"
    else:
        model[:, :3] = np.diag(shared)
        note = f"Hide differing {names[different][0]} channel (compare shared {' + '.join(names[shared])})"
    return model, note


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
        counts = np.bincount(levels, minlength=256)
        used = counts > 0
        x = np.bincount(levels, weights=b[:, c], minlength=256)[used] / counts[used]
        y = np.bincount(levels, weights=a[:, c], minlength=256)[used] / counts[used]
        weights = np.sqrt(counts[used])

        fit = least_squares(residual, curves[c], args=(x, y, weights), bounds=([0.05, 0.25, -0.5], [6, 4, 0.5]))
        if fit.success:
            curves[c] = fit.x.round(6)
    amp, exp, off = curves.T
    return curves, np.clip(amp * b**exp + off, 0, 1)


def _fit_table(a, b):
    curves = {}
    corrected = np.empty_like(b)
    penalty = np.diff(np.eye(16), n=2, axis=0)
    for c, name in enumerate("rgb"):
        x = b[:, c] * 15
        lo = np.minimum(x.astype(int), 14)
        t = x - lo

        def bins(weights, lo=lo):
            return np.bincount(lo, weights, minlength=15)

        diag = np.r_[bins((1-t)**2), 0] + np.r_[0, bins(t*t)]
        cross = bins(t*(1-t))
        gram = np.diag(diag) + np.diag(cross, 1) + np.diag(cross, -1)
        rhs = np.r_[bins((1-t)*a[:, c]), 0] + np.r_[0, bins(t*a[:, c])]
        knots = np.linalg.solve(gram + len(x)*0.0002*(penalty.T @ penalty) + 1e-7*np.eye(16), rhs)
        knots = knots.clip(0, 1).round(6)
        curves[name] = knots.tolist()
        corrected[:, c] = knots[lo]*(1-t) + knots[lo+1]*t
    return curves, corrected


def _tone(a: np.ndarray, b: np.ndarray, *, isolated: bool, nonlinear: bool) -> dict[str, Any] | None:
    before = _rms(a, b)
    if before < (0.01 if isolated else MIN_RMS_DIFFERENCE) or b.std() < 0.02 or a.std() < 0.02:
        return None

    active = a.std(axis=0) > 0 if isolated else np.ones(3, dtype=bool)
    shared = _fit_shared(a[:, active], b[:, active])
    shared[~active] = 0
    candidates = [("shared", shared), ("channel", _fit_per_channel(a, b)), ("full", _fit_full(a, b))]
    errors = [_rms(a, _apply(m, b)) for _, m in candidates]
    best_error = min(errors)
    for (name, model), error in zip(candidates, errors):
        if error <= max(best_error * SIMPLER_TOLERANCE, best_error + 0.005):
            break
    note = _describe(name, model)
    gamma = None
    response = model[:, :3]
    if nonlinear and best_error > 0.005:
        for base in [np.eye(3, 4), *(m for _, m in candidates)]:
            linear = _apply(base, b)
            curves, corrected = _fit_gamma(a, linear)
            score = _rms(a, corrected)
            if score < error and score < best_error * 0.995:
                model, error = base, score
                gain = corrected.std(axis=0) / np.maximum(linear.std(axis=0), 1e-8)
                response = gain[:, None] * base[:, :3]
                gamma = dict(zip("rgb", curves.tolist()))
                note = "contrast & gamma matched"
    table = None
    baseline = min(error, best_error)
    if nonlinear and baseline > 0.025:
        bases = [np.eye(3, 4), model]
        if not isolated:
            for weights in ([0.213, 0.715, 0.072], [0.45, 0.1, -0.45]):
                signal = b @ weights
                low, high = np.percentile(signal, [0.1, 99.9])
                if high - low > 0.15:
                    bases.append(np.tile(np.r_[weights, -low] / (high - low), (3, 1)))
        for base in bases:
            linear = _apply(base, b)
            knots, corrected = _fit_table(a, linear)
            score = _rms(a, corrected)
            if score >= error or baseline - score < max(0.015, 0.12 * baseline):
                continue
            gain = corrected.std(axis=0) / np.maximum(linear.std(axis=0), 1e-8)
            response = gain[:, None] * base[:, :3]
            model, error, table, gamma = base, score, knots, None
            note = "tone curves matched"
    variance = float(a.var(axis=0).mean())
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
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 2)


def _blur_match(a, b, mask):
    region = cv2.erode(mask.astype(np.uint8), np.ones((37, 37), np.uint8))
    count = region.sum()
    if count < MIN_PIXELS:
        return None
    sa, sb = (_detail(img)[region > 0].std() for img in (a, b))
    if max(sa, sb) < 1.55 * min(sa, sb) or max(sa, sb) == 0:
        return None
    target, sharp, soft = ("a", a, b) if sa > sb else ("b", b, a)

    def rms(img):
        return cv2.norm(img, soft, cv2.NORM_L2, region) / (255 * np.sqrt(3 * count))

    before = rms(sharp)

    def score(i):
        return rms(cv2.GaussianBlur(sharp, (0, 0), i / 10)), i

    _, coarse = min(map(score, range(6, 61, 6)))
    error, best = min(map(score, range(max(6, coarse-5), min(61, coarse+6))))
    sigma = best / 10
    if before - error < max(0.008, 0.1 * before):
        return None
    other = "B" if target == "a" else "A"
    return {"target": target, "sigma": sigma,
            "note": f"Soften panel {target.upper()} (σ = {sigma:g} px) to match panel {other}'s blur"}


def estimate_blur_match(img_a, img_b, matrix, *, homography=None):
    transform = np.asarray(matrix) if homography is None else np.reshape(homography, (3, 3))
    return _blur_match(img_a, *_warp(img_a, img_b, transform))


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


def estimate_photometric_steps(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> dict[str, Any]:
    result = {}
    matrix = np.asarray(matrix, dtype=np.float64)
    warped, mask = _warp(img_a, img_b, matrix)
    if matrix.shape == (2, 3) and (grid := estimate_local_warp(img_a, img_b, matrix)):
        result["local_warp"] = grid
        warped = _remap(warped, grid)
        mask &= _remap(mask.astype(np.uint8), grid) > 0
    pixels = _sample_overlap(img_a, warped, mask)
    if pixels is None:
        return {}
    color = _color_steps(*pixels)
    blur = _blur_match(img_a, warped, mask) if result else estimate_blur_match(img_a, img_b, matrix)
    if blur:
        softened = _sample_overlap(*_soften(img_a, warped, blur), mask)
        combined = _color_steps(*softened)
        before = _color_rms(color, *pixels)
        after = _color_rms(combined, *softened)
        if before - after >= max(0.008, 0.1 * before):
            return result | {"blur_match": blur} | combined
    return result | color


def _color_rms(align, a, b):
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
    return _rms(a, b)


def _color_steps(a, b):
    result = {}
    isolation = _isolate(a, b)
    if isolation is not None:
        model, note = isolation
        result["shared_channels"] = {
            "fe_color_matrix_a": _fe_matrix(model),
            "fe_color_matrix_b": _fe_matrix(model),
            "note": note,
        }
        a, b = _apply(model, a), _apply(model, b)
    color = _tone(a, b, isolated=isolation is not None, nonlinear=True)
    if color:
        result["color_match"] = color
    return result


def estimate_color_match(img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray) -> dict[str, Any] | None:
    """Return ``{"fe_color_matrix": [20 floats], "note": str}`` or None when no correction is warranted.

    ``img_a``/``img_b`` are BGR uint8 arrays; ``matrix`` is the 2×3 cv2 affine mapping B pixels to A pixels.
    """
    pixels = _shared_pixels(img_a, img_b, np.asarray(matrix, dtype=np.float64))
    if pixels is None:
        return None
    return _tone(*pixels, isolated=False, nonlinear=False)


estimate_photometric_match = estimate_photometric_steps


def refine_subpixel_translation(
    img_a: np.ndarray, img_b: np.ndarray, matrix: np.ndarray, *, max_shift: float = 2.5, min_rms_gain: float = 0.002
) -> tuple[np.ndarray, tuple[float, float]]:
    unchanged = matrix, (0.0, 0.0)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:, :2])) < 1e-6:
        return unchanged
    warped, mask = _warp(img_a, img_b, matrix)
    samples = _sample_overlap(img_a, warped, mask)
    if samples is None:
        return unchanged
    isolation = _isolate(*samples)
    projection = isolation[0] if isolation else np.eye(3, 4)
    weights = projection[:, :3].mean(axis=0)[::-1].astype(np.float32)
    try:
        _, shift = cv2.findTransformECC(
            cv2.transform(warped.astype(np.float32), weights[None, :]),
            cv2.transform(img_a.astype(np.float32), weights[None, :]),
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-5),
            mask.astype(np.uint8),
        )
    except cv2.error:
        return unchanged
    candidate = matrix.astype(np.float64)
    candidate[:, 2] = (candidate[:, 2] + shift[:, 2]).round(5)
    dx, dy = (candidate[:, 2] - matrix[:, 2]).tolist()
    if not np.hypot(dx, dy) <= max_shift:
        return unchanged
    shifted, valid = _warp(img_a, img_b, candidate)
    common = mask & valid
    if common.sum() < MIN_PIXELS:
        return unchanged
    def project(img):
        return cv2.transform(img, projection[:, :3][:, ::-1])

    target = project(img_a)
    region = common.astype(np.uint8)
    before = cv2.norm(target, project(warped), cv2.NORM_L2, region)
    after = cv2.norm(target, project(shifted), cv2.NORM_L2, region)
    gain = (before - after) / (255 * np.sqrt(3 * common.sum()))
    return (candidate, (dx, dy)) if gain > 0 and gain >= min_rms_gain else unchanged


def overlap_rms_change(img_a, img_b, original, updated):
    def warp(align):
        matrix = np.asarray(align["matrix"], dtype=float).reshape(3, 2).T
        if "homography" in align:
            matrix = np.reshape(align["homography"], (3, 3))
        warped, mask = _warp(img_a, img_b, matrix)
        if grid := align.get("local_warp"):
            warped = _remap(warped, grid)
            mask &= _remap(mask.astype(np.uint8), grid) > 0
        return warped, mask

    before, mask = warp(original)
    after, valid = warp(updated)
    common = mask & valid
    if common.sum() < MIN_PIXELS:
        return None

    def rendered_rms(align, warped):
        pixels = (img[common][:, ::-1] / 255.0 for img in _soften(img_a, warped, align.get("blur_match")))
        return _color_rms(align, *pixels)

    return rendered_rms(original, before), rendered_rms(updated, after)
