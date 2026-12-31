"""Scientific forensic augmentation pipeline for self-supervised copy-detection training.

Generates realistic paired views of biomedical figures (microscopy, fluorescence,
Western blots/gels, flow cytometry, histology) covering:
  - Arbitrary 0-360° rotation with inscribed/reflect-safe cropping (zero black corner artifacts)
  - Horizontal & vertical mirror flips + 90° multiples
  - Partial sub-crops (30%-90% area overlap) & zoom
  - Anisotropic aspect-ratio stretch (0.7x-1.4x)
  - Fluorescence RGB channel permutation, single-channel grayscale extraction,
    false-color LUT recoloring, stain color jitter, and luminance inversion (blots)
  - Gamma (0.4-2.5), brightness/contrast crush, Gaussian blur, JPEG compression (35-95),
    additive Gaussian/shot sensor noise
  - Synthetic panel labels (A, B, Control, 100 um scale bars, arrows, corner boxes)
    so embeddings learn to ignore overlays and focus on image content.
"""

from __future__ import annotations

import math
import random
from typing import Tuple

import cv2 as cv
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# False-color LUTs mimicking GFP, RFP, DAPI, Cy5, FITC, Viridis, Hot/Magma tints
_FALSE_COLOR_TINTS = [
    np.array([0.10, 1.00, 0.15], dtype=np.float32),  # GFP green
    np.array([1.00, 0.12, 0.12], dtype=np.float32),  # RFP/TRITC red
    np.array([0.15, 0.35, 1.00], dtype=np.float32),  # DAPI blue
    np.array([1.00, 0.15, 0.85], dtype=np.float32),  # Magenta / Cy5
    np.array([0.12, 0.90, 0.95], dtype=np.float32),  # Cyan
    np.array([1.00, 0.85, 0.12], dtype=np.float32),  # Yellow / YFP
]

_PANEL_LABELS = [
    "A", "B", "C", "D", "E", "F", "a", "b", "c", "d",
    "Control", "Ctrl", "Mock", "Vehicle", "WT", "KO", "OE",
    "siNC", "siRNA", "NC", "Sham", "Model", "Treat", "0 h", "24 h", "48 h",
    "DAPI", "GFP", "RFP", "Merge", "Merge ", "H&E", "TUNEL", "Ki67",
]

_SCALE_LABELS = ["10 um", "20 um", "50 um", "100 um", "200 um", "500 um", "1 mm"]


def _rotate_inscribed_safe(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by arbitrary angle using reflect border + largest inscribed crop.

    Prevents black triangle corner artifacts while preserving genuine rotated content.
    """
    h, w = rgb.shape[:2]
    if abs(angle_deg) < 1e-3:
        return rgb
    cx, cy = w * 0.5, h * 0.5
    M = cv.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    # Use BORDER_REFLECT_101 so even near edges there are zero black triangles
    rotated = cv.warpAffine(
        rgb,
        M,
        (w, h),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )
    # Compute largest axis-aligned rectangle inside rotated frame (clamped so we keep >= 62% side)
    rad = abs(math.radians(angle_deg % 180.0))
    if rad > math.pi * 0.5:
        rad = math.pi - rad
    sin_a, cos_a = math.sin(rad), math.cos(rad)
    # For a w x h rectangle rotated by rad, inscribed same-aspect scale factor:
    denom = max(cos_a + sin_a * max(w / max(h, 1), h / max(w, 1)), 1.0)
    keep_frac = max(0.64, min(1.0, 1.0 / denom))
    nw = max(24, int(round(w * keep_frac)))
    nh = max(24, int(round(h * keep_frac)))
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    return np.ascontiguousarray(rotated[y0 : y0 + nh, x0 : x0 + nw])


def _random_subcrop(
    rgb: np.ndarray,
    rng: random.Random,
    *,
    area_range: Tuple[float, float] = (0.35, 0.92),
    aspect_stretch: Tuple[float, float] = (0.72, 1.38),
) -> np.ndarray:
    """Random partial sub-crop with optional mild aspect ratio distortion."""
    h, w = rgb.shape[:2]
    area = float(h * w)
    orig_aspect = float(w) / float(max(h, 1))
    for _ in range(8):
        target_area = rng.uniform(area_range[0], area_range[1]) * area
        stretch = math.exp(rng.uniform(math.log(aspect_stretch[0]), math.log(aspect_stretch[1])))
        target_aspect = orig_aspect * stretch
        nw = int(round(math.sqrt(target_area * target_aspect)))
        nh = int(round(math.sqrt(target_area / max(target_aspect, 1e-4))))
        if 24 <= nw <= w and 24 <= nh <= h:
            x0 = rng.randint(0, w - nw)
            y0 = rng.randint(0, h - nh)
            return np.ascontiguousarray(rgb[y0 : y0 + nh, x0 : x0 + nw])
    # Fallback centered crop
    frac = math.sqrt(rng.uniform(area_range[0], area_range[1]))
    nw = max(24, int(round(w * frac)))
    nh = max(24, int(round(h * frac)))
    x0 = rng.randint(0, max(0, w - nw))
    y0 = rng.randint(0, max(0, h - nh))
    return np.ascontiguousarray(rgb[y0 : y0 + nh, x0 : x0 + nw])


def _anisotropic_stretch(rgb: np.ndarray, rng: random.Random, ratio_range: Tuple[float, float] = (0.70, 1.40)) -> np.ndarray:
    h, w = rgb.shape[:2]
    ratio = math.exp(rng.uniform(math.log(ratio_range[0]), math.log(ratio_range[1])))
    if ratio >= 1.0:
        nw = max(24, int(round(w * ratio)))
        nh = h
    else:
        nw = w
        nh = max(24, int(round(h / ratio)))
    nw = min(nw, 1024)
    nh = min(nh, 1024)
    return cv.resize(rgb, (nw, nh), interpolation=cv.INTER_LINEAR)


def _photometric_and_channel_aug(rgb: np.ndarray, rng: random.Random, heavy: bool) -> np.ndarray:
    img = rgb.astype(np.float32) / 255.0

    # 1. Channel / color transforms (fluorescence swaps, grayscale, LUT recoloring, inversion)
    p_mode = rng.random()
    if p_mode < (0.20 if heavy else 0.12):
        # Permute RGB channels (GFP <-> RFP <-> DAPI)
        perm = [0, 1, 2]
        rng.shuffle(perm)
        if perm == [0, 1, 2]:
            perm = [1, 2, 0]
        img = img[:, :, perm]
    elif p_mode < (0.35 if heavy else 0.22):
        # Extract single strongest or random channel -> grayscale or false-color LUT!
        ch_stds = [float(img[:, :, c].std()) for c in range(3)]
        if rng.random() < 0.65:
            ch_idx = int(np.argmax(ch_stds))
            plane = img[:, :, ch_idx]
        else:
            plane = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        # Percentile stretch single channel
        lo, hi = np.percentile(plane, (1.0, 99.5))
        if hi > lo + 1e-4:
            plane = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
        if rng.random() < 0.45:
            # False-color LUT tint
            tint = rng.choice(_FALSE_COLOR_TINTS)
            img = plane[:, :, None] * tint[None, None, :]
        else:
            img = np.repeat(plane[:, :, None], 3, axis=2)
    elif p_mode < (0.45 if heavy else 0.28):
        # Luminance inversion (very common in Western blots / gel strips / inverted microscopy)
        img = 1.0 - img

    # 2. Stain / color jitter (brightness, contrast, gamma, HSV hue/sat shift)
    if rng.random() < (0.85 if heavy else 0.60):
        gamma = math.exp(rng.uniform(math.log(0.45 if heavy else 0.65), math.log(2.35 if heavy else 1.60)))
        img = np.power(np.clip(img, 1e-5, 1.0), gamma)
        contrast = rng.uniform(0.60 if heavy else 0.78, 1.55 if heavy else 1.28)
        brightness = rng.uniform(-0.14 if heavy else -0.08, 0.14 if heavy else 0.08)
        mean_val = float(img.mean())
        img = np.clip((img - mean_val) * contrast + mean_val + brightness, 0.0, 1.0)

    if rng.random() < (0.55 if heavy else 0.30):
        u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        hsv = cv.cvtColor(u8, cv.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-30.0 if heavy else -12.0, 30.0 if heavy else 12.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.50 if heavy else 0.75, 1.55 if heavy else 1.30), 0, 255)
        img = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2RGB).astype(np.float32) / 255.0

    # 3. Sensor noise
    if rng.random() < (0.40 if heavy else 0.20):
        sigma = rng.uniform(0.01, 0.055 if heavy else 0.03)
        noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)

    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

    # 4. Gaussian blur or downscale-upscale resampling blur
    if rng.random() < (0.35 if heavy else 0.18):
        if rng.random() < 0.5:
            k = rng.choice([3, 5])
            u8 = cv.GaussianBlur(u8, (k, k), sigmaX=rng.uniform(0.4, 1.4))
        else:
            h, w = u8.shape[:2]
            scale = rng.uniform(0.45, 0.75)
            small = cv.resize(u8, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv.INTER_AREA)
            u8 = cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)

    # 5. JPEG compression artifacts (quality 35-95)
    if rng.random() < (0.55 if heavy else 0.30):
        q = rng.randint(35 if heavy else 55, 95)
        ok, enc = cv.imencode(".jpg", cv.cvtColor(u8, cv.COLOR_RGB2BGR), [int(cv.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv.imdecode(enc, cv.IMREAD_COLOR)
            if dec is not None:
                u8 = cv.cvtColor(dec, cv.COLOR_BGR2RGB)

    return u8


def _paste_synthetic_annotations(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Overlay realistic scientific panel labels, scale bars, and arrows on random corners."""
    out = rgb.copy()
    h, w = out.shape[:2]
    if min(h, w) < 48:
        return out

    mean_lum = float(out.mean())
    fg = (255, 255, 255) if mean_lum < 128 else (15, 15, 15)
    bg = (15, 15, 15) if mean_lum < 128 else (248, 248, 248)

    # 1. Corner panel letter or condition label
    if rng.random() < 0.75:
        txt = rng.choice(_PANEL_LABELS)
        font = rng.choice([cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX])
        scale = max(0.35, min(1.1, min(h, w) / 220.0 * rng.uniform(0.75, 1.35)))
        thick = max(1, int(round(scale * 2.0)))
        (tw, th), bl = cv.getTextSize(txt, font, scale, thick)
        corner = rng.randint(0, 3)
        pad = max(4, min(h, w) // 25)
        if corner == 0:
            x, y = pad, pad + th
        elif corner == 1:
            x, y = max(pad, w - tw - pad), pad + th
        elif corner == 2:
            x, y = pad, max(pad + th, h - pad)
        else:
            x, y = max(pad, w - tw - pad), max(pad + th, h - pad)
        if rng.random() < 0.55:
            # Semi-opaque label box (like white box in top-left corner of microscopy panels)
            x1 = max(0, x - 3)
            y1 = max(0, y - th - 3)
            x2 = min(w, x + tw + 3)
            y2 = min(h, y + bl + 2)
            cv.rectangle(out, (x1, y1), (x2, y2), bg, -1)
        cv.putText(out, txt, (x, y), font, scale, fg, thick, cv.LINE_AA)

    # 2. Scale bar in bottom-right or bottom-left corner
    if rng.random() < 0.60:
        bar_w = max(12, int(w * rng.uniform(0.10, 0.24)))
        bar_h = max(2, int(h * rng.uniform(0.012, 0.028)))
        pad = max(6, min(h, w) // 18)
        y1 = max(0, h - pad - bar_h)
        x1 = max(0, w - pad - bar_w) if rng.random() < 0.75 else pad
        bar_col = (255, 255, 255) if rng.random() < 0.7 else (10, 10, 10)
        cv.rectangle(out, (x1, y1), (min(w - 1, x1 + bar_w), min(h - 1, y1 + bar_h)), bar_col, -1)
        if rng.random() < 0.55:
            stxt = rng.choice(_SCALE_LABELS)
            sc = max(0.30, min(0.75, min(h, w) / 300.0))
            cv.putText(out, stxt, (x1, max(12, y1 - 3)), cv.FONT_HERSHEY_SIMPLEX, sc, bar_col, 1, cv.LINE_AA)

    # 3. Occasional arrow / arrowhead / small ROI box
    if rng.random() < 0.30:
        p1 = (rng.randint(w // 6, 5 * w // 6), rng.randint(h // 6, 5 * h // 6))
        dx = rng.randint(-w // 5, w // 5)
        dy = rng.randint(-h // 5, h // 5)
        p2 = (max(4, min(w - 4, p1[0] + dx)), max(4, min(h - 4, p1[1] + dy)))
        col = rng.choice([(255, 255, 255), (255, 40, 40), (255, 230, 30), (20, 20, 20)])
        cv.arrowedLine(out, p1, p2, col, max(1, min(h, w) // 120), tipLength=0.28)

    return out


def to_normalized_tensor(rgb: np.ndarray, input_size: int = 224) -> torch.Tensor:
    """Resize RGB uint8 to input_size x input_size and apply ImageNet normalization -> float32 [3, H, W]."""
    resized = cv.resize(rgb, (input_size, input_size), interpolation=cv.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def preprocess_bgr_for_eval(bgr: np.ndarray, input_size: int = 224) -> np.ndarray:
    """Exact production preprocessing matching batch_scanner/panel_index.py SscdOnnxEmbedder."""
    if bgr.ndim == 2:
        rgb = cv.cvtColor(bgr, cv.COLOR_GRAY2RGB)
    elif bgr.shape[2] == 4:
        rgb = cv.cvtColor(bgr, cv.COLOR_BGRA2RGB)
    else:
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    resized = cv.resize(rgb, (input_size, input_size), interpolation=cv.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


class ForensicPairAugmenter:
    """Generate two paired forensic views (view1, view2) from a single RGB panel.

    View 1 is mild-to-moderate (preserving clean panel structure, optionally flipped/cropped/labeled).
    View 2 applies the full forensic attack suite (0-360° rotation, flips, partial crops,
    aspect stretch, channel swap/recolor/inversion, gamma/contrast/blur/JPEG/noise, synthetic labels).
    """

    def __init__(self, input_size: int = 224, strong_prob: float = 0.85):
        self.input_size = int(input_size)
        self.strong_prob = float(strong_prob)

    def _transform_single(self, rgb: np.ndarray, rng: random.Random, *, heavy: bool) -> torch.Tensor:
        img = rgb

        # Geometric: crop + flip + rotation + stretch (capped so paired views always retain overlap)
        if heavy:
            did_arb_rot = False
            # 1. Rotation: 90/180/270 (very common in scientific reuse) OR arbitrary 0-360°
            r_mode = rng.random()
            if r_mode < 0.35:
                k = rng.choice([1, 2, 3])
                img = np.ascontiguousarray(np.rot90(img, k))
            elif r_mode < 0.65:
                angle = rng.uniform(0.0, 360.0)
                img = _rotate_inscribed_safe(img, angle)
                did_arb_rot = True
            # 2. H/V flip
            if rng.random() < 0.50:
                img = np.ascontiguousarray(img[:, ::-1])
            if rng.random() < 0.35:
                img = np.ascontiguousarray(img[::-1, :])
            # 3. Partial sub-crop (gentler when arbitrary rotation already inscribed-cropped)
            if rng.random() < 0.85:
                area_rng = (0.55, 0.96) if did_arb_rot else (0.30, 0.90)
                img = _random_subcrop(img, rng, area_range=area_rng, aspect_stretch=(0.74, 1.35))
            # 4. Anisotropic stretch
            if rng.random() < 0.30:
                img = _anisotropic_stretch(img, rng, ratio_range=(0.72, 1.38))
        else:
            # Mild view: often clean or gentle crop/jitter so clean-vs-edited pairs stay sharp
            if rng.random() < 0.65:
                img = _random_subcrop(img, rng, area_range=(0.72, 1.00), aspect_stretch=(0.90, 1.12))
            if rng.random() < 0.25:
                img = np.ascontiguousarray(img[:, ::-1])
            if rng.random() < 0.20:
                k = rng.choice([1, 2, 3])
                img = np.ascontiguousarray(np.rot90(img, k))

        # Photometric & channel transforms
        if heavy or rng.random() < 0.65:
            img = _photometric_and_channel_aug(img, rng, heavy=heavy)

        # Synthetic scientific annotations (panel letters, scale bars, arrows)
        if rng.random() < (0.40 if heavy else 0.20):
            img = _paste_synthetic_annotations(img, rng)

        return to_normalized_tensor(img, self.input_size)

    def __call__(self, rgb: np.ndarray, rng: random.Random | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        r = rng or random
        v1 = self._transform_single(rgb, r, heavy=(r.random() < 0.12))
        v2 = self._transform_single(rgb, r, heavy=(r.random() < self.strong_prob))
        return v1, v2

    def transform_real_pair(
        self,
        rgb_a: np.ndarray,
        rgb_b: np.ndarray,
        rng: random.Random | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Light symmetric jitter on genuine verified duplication pairs during Stage 2 polish."""
        r = rng or random
        # Apply random shared dihedral orientation so real pairs don't memorize orientation,
        # plus independent mild jitter (crop 82-100%, mild gamma/JPEG/annotations)
        if r.random() < 0.5:
            rgb_a = np.ascontiguousarray(rgb_a[:, ::-1])
            rgb_b = np.ascontiguousarray(rgb_b[:, ::-1])
        k = r.randint(0, 3)
        if k:
            rgb_a = np.ascontiguousarray(np.rot90(rgb_a, k))
            rgb_b = np.ascontiguousarray(np.rot90(rgb_b, k))

        def light(im: np.ndarray) -> torch.Tensor:
            if r.random() < 0.65:
                im = _random_subcrop(im, r, area_range=(0.80, 1.00), aspect_stretch=(0.92, 1.08))
            if r.random() < 0.45:
                im = _photometric_and_channel_aug(im, r, heavy=False)
            if r.random() < 0.20:
                im = _paste_synthetic_annotations(im, r)
            return to_normalized_tensor(im, self.input_size)

        return light(rgb_a), light(rgb_b)


def _apply_clahe_rgb(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply luminance CLAHE (common in microscopy/fluorescence/blot preprocessing)."""
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    clip = rng.uniform(1.5, 4.0)
    grid = rng.choice([4, 8])
    clahe = cv.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv.cvtColor(lab, cv.COLOR_LAB2RGB)


class ForensicPairAugmenterV2:
    """Calibrated scientific forensic augmenter for v2 Blood-native SSCD fine-tuning.

    Covers all real scientific reuse attacks (90/180/270° + small-angle rotations,
    H/V flips, partial crops/zooms, mild aspect stretch, fluorescence RGB channel swaps /
    LUT / blot inversion, CLAHE, brightness/contrast/gamma, JPEG/blur/noise, synthetic
    panel labels) while avoiding stacking 5+ destructive distortions simultaneously so
    fine-grained spatial texture and retrieval precision stay razor-sharp.
    """

    def __init__(self, input_size: int = 224, strong_prob: float = 0.72, return_uint8: bool = False):
        self.input_size = int(input_size)
        self.strong_prob = float(strong_prob)
        self.return_uint8 = bool(return_uint8)

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        if self.return_uint8:
            resized = cv.resize(rgb, (self.input_size, self.input_size), interpolation=cv.INTER_AREA)
            return torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)))
        return to_normalized_tensor(rgb, self.input_size)

    def _transform_anchor(self, rgb: np.ndarray, rng: random.Random) -> torch.Tensor:
        img = rgb
        # 50% clean (exact gallery distribution), 50% mild realistic variation
        if rng.random() < 0.50:
            if rng.random() < 0.60:
                img = _random_subcrop(img, rng, area_range=(0.82, 1.00), aspect_stretch=(0.94, 1.06))
            if rng.random() < 0.25:
                img = np.ascontiguousarray(img[:, ::-1])
            if rng.random() < 0.20:
                img = np.ascontiguousarray(np.rot90(img, rng.choice([1, 2, 3])))
            if rng.random() < 0.30:
                q = rng.randint(70, 96)
                ok, enc = cv.imencode(".jpg", cv.cvtColor(img, cv.COLOR_RGB2BGR), [int(cv.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv.imdecode(enc, cv.IMREAD_COLOR)
                    if dec is not None:
                        img = cv.cvtColor(dec, cv.COLOR_BGR2RGB)
            if rng.random() < 0.15:
                img = _paste_synthetic_annotations(img, rng)
        return self._to_tensor(img)

    def _transform_attack(self, rgb: np.ndarray, rng: random.Random) -> torch.Tensor:
        img = rgb
        heavy = rng.random() < self.strong_prob

        # 1. Geometric attack (balanced: 90°/180°/270° + small angles + H/V flip + realistic partial crops)
        did_arb_rot = False
        if heavy:
            r_mode = rng.random()
            if r_mode < 0.36:
                img = np.ascontiguousarray(np.rot90(img, rng.choice([1, 2, 3])))
            elif r_mode < 0.54:
                # Small-to-moderate arbitrary angles (plus occasional larger tilt)
                angle = rng.uniform(-35.0, 35.0) if rng.random() < 0.75 else rng.uniform(0.0, 360.0)
                img = _rotate_inscribed_safe(img, angle)
                did_arb_rot = True

            if rng.random() < 0.45:
                img = np.ascontiguousarray(img[:, ::-1])
            if rng.random() < 0.28:
                img = np.ascontiguousarray(img[::-1, :])

            if rng.random() < 0.78:
                area_rng = (0.64, 0.96) if did_arb_rot else (0.40, 0.92)
                img = _random_subcrop(img, rng, area_range=area_rng, aspect_stretch=(0.82, 1.22))
            elif rng.random() < 0.25:
                img = _anisotropic_stretch(img, rng, ratio_range=(0.80, 1.25))
        else:
            if rng.random() < 0.70:
                img = _random_subcrop(img, rng, area_range=(0.68, 0.98), aspect_stretch=(0.90, 1.12))
            if rng.random() < 0.35:
                img = np.ascontiguousarray(img[:, ::-1])
            if rng.random() < 0.25:
                img = np.ascontiguousarray(np.rot90(img, rng.choice([1, 2, 3])))

        # 2. Photometric / channel / CLAHE attack (at most one major color mode + moderate tone/compression)
        p_col = rng.random()
        if heavy and p_col < 0.16:
            # RGB channel swap (fluorescence)
            perm = [0, 1, 2]
            rng.shuffle(perm)
            if perm == [0, 1, 2]:
                perm = [1, 2, 0]
            img = np.ascontiguousarray(img[:, :, perm])
        elif heavy and p_col < 0.28:
            # Single-channel grayscale or false-color LUT
            f = img.astype(np.float32) / 255.0
            ch_stds = [float(f[:, :, c].std()) for c in range(3)]
            plane = f[:, :, int(np.argmax(ch_stds))] if rng.random() < 0.65 else (
                0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
            )
            lo, hi = np.percentile(plane, (1.0, 99.5))
            if hi > lo + 1e-4:
                plane = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
            if rng.random() < 0.45:
                tint = rng.choice(_FALSE_COLOR_TINTS)
                f = plane[:, :, None] * tint[None, None, :]
            else:
                f = np.repeat(plane[:, :, None], 3, axis=2)
            img = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        elif heavy and p_col < 0.36:
            # Luminance inversion (Western blots / gels)
            img = 255 - img
        elif p_col < 0.54:
            # CLAHE contrast equalization
            img = _apply_clahe_rgb(img, rng)

        # Moderate gamma / brightness / contrast jitter
        if rng.random() < (0.72 if heavy else 0.45):
            f = img.astype(np.float32) / 255.0
            gamma = math.exp(rng.uniform(math.log(0.60 if heavy else 0.75), math.log(1.75 if heavy else 1.35)))
            f = np.power(np.clip(f, 1e-5, 1.0), gamma)
            contrast = rng.uniform(0.72 if heavy else 0.85, 1.38 if heavy else 1.20)
            brightness = rng.uniform(-0.10 if heavy else -0.06, 0.10 if heavy else 0.06)
            m = float(f.mean())
            f = np.clip((f - m) * contrast + m + brightness, 0.0, 1.0)
            img = np.clip(f * 255.0, 0, 255).astype(np.uint8)

        # Mild HSV shift
        if rng.random() < (0.30 if heavy else 0.15):
            hsv = cv.cvtColor(img, cv.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-18.0, 18.0)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.65, 1.40), 0, 255)
            img = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2RGB)

        # Blur or resampling (mild)
        if rng.random() < (0.22 if heavy else 0.12):
            if rng.random() < 0.5:
                img = cv.GaussianBlur(img, (3, 3), sigmaX=rng.uniform(0.4, 1.1))
            else:
                h, w = img.shape[:2]
                scale = rng.uniform(0.55, 0.82)
                small = cv.resize(img, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv.INTER_AREA)
                img = cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)

        # Mild sensor noise
        if rng.random() < (0.20 if heavy else 0.10):
            sigma = rng.uniform(2.0, 9.0)
            noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # JPEG compression
        if rng.random() < (0.45 if heavy else 0.25):
            q = rng.randint(45 if heavy else 65, 95)
            ok, enc = cv.imencode(".jpg", cv.cvtColor(img, cv.COLOR_RGB2BGR), [int(cv.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv.imdecode(enc, cv.IMREAD_COLOR)
                if dec is not None:
                    img = cv.cvtColor(dec, cv.COLOR_BGR2RGB)

        # Synthetic panel labels / scale bars
        if rng.random() < (0.28 if heavy else 0.15):
            img = _paste_synthetic_annotations(img, rng)

        return self._to_tensor(img)

    def __call__(self, rgb: np.ndarray, rng: random.Random | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        r = rng or random
        return self._transform_anchor(rgb, r), self._transform_attack(rgb, r)

    def transform_real_pair(
        self,
        rgb_a: np.ndarray,
        rgb_b: np.ndarray,
        rng: random.Random | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r = rng or random
        if r.random() < 0.5:
            rgb_a = np.ascontiguousarray(rgb_a[:, ::-1])
            rgb_b = np.ascontiguousarray(rgb_b[:, ::-1])
        k = r.randint(0, 3)
        if k:
            rgb_a = np.ascontiguousarray(np.rot90(rgb_a, k))
            rgb_b = np.ascontiguousarray(np.rot90(rgb_b, k))

        def light(im: np.ndarray) -> torch.Tensor:
            if r.random() < 0.55:
                im = _random_subcrop(im, r, area_range=(0.84, 1.00), aspect_stretch=(0.94, 1.06))
            if r.random() < 0.30:
                q = r.randint(65, 95)
                ok, enc = cv.imencode(".jpg", cv.cvtColor(im, cv.COLOR_RGB2BGR), [int(cv.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv.imdecode(enc, cv.IMREAD_COLOR)
                    if dec is not None:
                        im = cv.cvtColor(dec, cv.COLOR_BGR2RGB)
            if r.random() < 0.15:
                im = _paste_synthetic_annotations(im, r)
            return self._to_tensor(im)

        return light(rgb_a), light(rgb_b)
