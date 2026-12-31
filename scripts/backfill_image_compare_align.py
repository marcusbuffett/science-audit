"""Compute verified SIFT affine alignment matrices for reader_brief.image_compare.

Enables pixel-locked SVG Fade Overlay in ImageComparator.tsx without ever altering
the stored primary-source PNG crops. When a pair cannot be geometrically aligned
with high confidence (or already fails identity ZNCC), marks overlay_aligned=false
so readers never see an unaligned blur.

When panel B also differs in tone from panel A inside the aligned overlap (brightness/contrast,
tint, channel swap or inverted polarity), ``align.color_match`` carries the 4×5 feColorMatrix that
the explainer applies to B (see ``image_compare_color.py``). Nothing is written without ``--apply``;
``--dry-run`` (the default) only reports.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.audit_db import connect
from scripts.image_compare_align import valid_homography, validate_image_compare_align
from scripts.image_compare_color import (
    estimate_photometric_steps,
    overlap_metrics,
    refine_subpixel_translation,
)

CACHE_DIR = Path("/tmp/image_align_cache")


def download_image(url: str) -> np.ndarray | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24] + ".png"
    path = CACHE_DIR / key
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "science-audit-align/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        path.write_bytes(data)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return img


def compute_overlap_zncc(img_a: np.ndarray, img_b: np.ndarray, M: np.ndarray) -> tuple[float, float]:
    """Warp img_b into img_a frame via 2x3 matrix M and compute best ZNCC + overlap fraction."""
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    warp = cv2.warpPerspective if M.shape == (3, 3) else cv2.warpAffine
    warped = warp(img_b, M, (aw, ah))
    mask = warp(np.full((bh, bw), 255, dtype=np.uint8), M, (aw, ah), flags=cv2.INTER_NEAREST) > 127
    # Erode 2px to avoid border interpolation artifacts
    if mask.sum() < 200:
        return 0.0, 0.0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1) > 0
    area = int(mask.sum())
    overlap_frac = area / float(aw * ah)
    if area < 200 or overlap_frac < 0.08:
        return 0.0, overlap_frac

    def zncc_1d(u: np.ndarray, v: np.ndarray) -> float:
        u = u.astype(np.float64)
        v = v.astype(np.float64)
        u -= u.mean()
        v -= v.mean()
        denom = math.sqrt(float((u * u).sum() * (v * v).sum()))
        if denom < 1e-9:
            return 0.0
        return float((u * v).sum() / denom)

    best = zncc_1d(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)[mask], cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)[mask])
    # Also check individual channels (fluorescence / recolored stains)
    for c in range(3):
        z = zncc_1d(img_a[:, :, c][mask], warped[:, :, c][mask])
        best = max(best, z)
    # Also check gradient magnitude correlation (invariant to stain/color shift!)
    ga = cv2.Sobel(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3) ** 2 + \
         cv2.Sobel(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1, ksize=3) ** 2
    gb = cv2.Sobel(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3) ** 2 + \
         cv2.Sobel(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1, ksize=3) ** 2
    gz = zncc_1d(np.sqrt(ga[mask]), np.sqrt(gb[mask]))
    return max(best, gz), overlap_frac


def matrix_sanity(M: np.ndarray, aw: int, ah: int, bw: int, bh: int) -> bool:
    if M is None or M.shape != (2, 3) or not np.all(np.isfinite(M)):
        return False
    det = abs(float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
    if det < 0.08 or det > 12.0:
        return False
    sx = math.hypot(float(M[0, 0]), float(M[1, 0]))
    sy = math.hypot(float(M[0, 1]), float(M[1, 1]))
    if min(sx, sy) < 0.25 or max(sx, sy) > 4.0:
        return False
    return max(sx, sy) / min(sx, sy) <= 3.0


def _minimum_correlation(matrix):
    sx, sy = np.linalg.norm(matrix[:, :2], axis=0)
    return 0.72 if max(sx, sy) > 1.85 * min(sx, sy) else 0.62


def _fallback_views(a, b):
    for fx, fy in [(1/1.75, 1.), (1., 1/1.75)]:
        squeezed = cv2.resize(b, None, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
        yield a, squeezed, np.diag([fx, fy, 1.])
    coarse_a, coarse_b = (cv2.GaussianBlur(img, (0, 0), 2.5) for img in (a, b))
    yield coarse_a, coarse_b, np.eye(3)

    def gradients(img):
        dx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
        magnitude = cv2.magnitude(dx, dy)
        orientation = (dx*dx - dy*dy) / (magnitude + 1e-6)
        return (cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                for channel in (magnitude, orientation))

    for left, right in zip(gradients(coarse_a), gradients(coarse_b)):
        yield left, right, np.eye(3)


def estimate_alignment(img_a: np.ndarray, img_b: np.ndarray) -> dict[str, Any]:
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]

    # Candidate 0: direct resize identity (B stretched/scaled to A frame)
    M_id = np.array([[aw / float(bw), 0.0, 0.0], [0.0, ah / float(bh), 0.0]], dtype=np.float64)
    id_zncc, _ = compute_overlap_zncc(img_a, img_b, M_id)

    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
    bf = cv2.BFMatcher()

    def channels_for(img: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Try gray first, plus CLAHE-enhanced gray for low-contrast / recolored microscopy
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
        return [gray, clahe, img[:, :, 0], img[:, :, 1], img[:, :, 2]]

    a_chans = channels_for(img_a)
    b_chans = channels_for(img_b)

    best_cand: dict[str, Any] | None = None

    # Test original, hflip, vflip of B
    flips = [
        ("none", None, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ("hflip", 1, np.array([[-1.0, 0.0, float(bw)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ("vflip", 0, np.array([[1.0, 0.0, 0.0], [0.0, -1.0, float(bh)], [0.0, 0.0, 1.0]])),
    ]

    matches = []
    best_affine = 0.0
    diagnostics = {"zncc": 0.0, "inliers": 0, "overlap_frac": 0.0}

    def try_view(a_view, b_view, squeeze):
        nonlocal best_cand, best_affine
        kp_a, des_a = sift.detectAndCompute(a_view, None)
        if des_a is None or len(kp_a) < 8:
            return
        for flip_name, flip_code, F_mat in flips:
            F_mat = squeeze @ F_mat
            b_img_c = b_view if flip_code is None else cv2.flip(b_view, flip_code)
            kp_b, des_b = sift.detectAndCompute(b_img_c, None)
            if des_b is None or len(kp_b) < 8:
                continue
            raw_matches = bf.knnMatch(des_b, des_a, k=2)
            good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
            if len(good) < 8:
                continue
            pts_b = np.float32([kp_b[m.queryIdx].pt for m in good])
            pts_a = np.float32([kp_a[m.trainIdx].pt for m in good])

            if len(good) >= 12:
                original = cv2.perspectiveTransform(pts_b[:, None], np.linalg.inv(F_mat))[:, 0]
                matches.append((original, pts_a, flip_name))

            for fn_name, est_fn in (
                ("sim", cv2.estimateAffinePartial2D),
                ("aff", cv2.estimateAffine2D),
            ):
                M_flip, inl = est_fn(pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=4000)
                if M_flip is None or inl is None:
                    continue
                n_inl = int(inl.sum())
                if n_inl < 12:
                    continue
                M3 = np.vstack([M_flip, [0.0, 0.0, 1.0]]) @ F_mat
                M = M3[:2, :]
                if not matrix_sanity(M, aw, ah, bw, bh):
                    continue
                zncc, overlap_frac = compute_overlap_zncc(img_a, img_b, M)
                if zncc > diagnostics["zncc"]:
                    diagnostics.update(zncc=round(zncc, 4), inliers=n_inl, overlap_frac=round(overlap_frac, 3))
                if overlap_frac < 0.12:
                    continue
                best_affine = max(best_affine, zncc)
                if zncc < _minimum_correlation(M):
                    continue
                score = zncc + min(n_inl, 150) * 0.001 + (0.015 if fn_name == "sim" else 0.0)
                if best_cand is None or score > best_cand["score"]:
                    best_cand = {
                        "M": M,
                        "zncc": zncc,
                        "inliers": n_inl,
                        "overlap_frac": overlap_frac,
                        "flip": flip_name,
                        "kind": fn_name,
                        "score": score,
                    }

    for a_view, b_view in zip(a_chans, b_chans):
        try_view(a_view, b_view, np.eye(3))
        if best_cand and best_cand["zncc"] >= 0.80 and best_cand["inliers"] >= 25:
            break

    if best_affine < 0.78:
        for view in _fallback_views(a_chans[0], b_chans[0]):
            try_view(*view)
            if best_affine >= 0.78:
                break

    if best_affine < 0.78:
        for src, dst, flip in sorted(matches, key=lambda pair: -len(pair[0])):
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.5, maxIters=1200)
            if H is None or mask.sum() < 12 or not valid_homography(H.ravel().tolist(), bw, bh):
                continue
            if abs(H[2, 0])*bw + abs(H[2, 1])*bh < 1e-6:
                continue
            keep = mask.ravel().astype(bool)
            x, y = src[keep], dst[keep]
            design = np.column_stack((x, np.ones(len(x))))
            coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            M = coeff.T
            if rank < 3 or not matrix_sanity(M, aw, ah, bw, bh):
                continue
            projected = cv2.perspectiveTransform(x[:, None], H)[:, 0]
            improvement = np.linalg.norm(design @ coeff - y, axis=1) - np.linalg.norm(projected - y, axis=1)
            if improvement.mean() < 1.5:
                continue
            zncc, overlap = compute_overlap_zncc(img_a, img_b, H)
            if overlap < 0.12 or zncc < _minimum_correlation(M):
                continue
            affine_corr, _ = compute_overlap_zncc(img_a, img_b, M)
            if zncc - max(affine_corr, best_affine, id_zncc) < 0.04:
                continue
            if not best_cand or zncc > best_cand["zncc"]:
                best_cand = {"M": M, "H": H.ravel().tolist(), "zncc": zncc, "inliers": len(x),
                             "overlap_frac": overlap, "flip": flip, "kind": "perspective"}

    if best_cand:
        M = best_cand["M"]
        # Decompose for human-readable note
        det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
        sx = math.hypot(float(M[0, 0]), float(M[1, 0]))
        sy = math.hypot(float(M[0, 1]), float(M[1, 1]))
        scale = math.sqrt(sx * sy)
        # Rotation angle (before any flip)
        if det < 0:
            angle = math.degrees(math.atan2(float(M[1, 0]), -float(M[0, 0])))
        else:
            angle = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
        # Normalize angle to (-180, 180]
        while angle <= -180:
            angle += 360
        while angle > 180:
            angle -= 360
        tx, ty = float(M[0, 2]), float(M[1, 2])
        parts = ["perspective corrected"] if "H" in best_cand else []
        if det < 0:
            parts.append("mirrored")
        if abs(angle) >= 2.0:
            parts.append(f"rot {angle:+.0f}°")
        if max(sx, sy) > 1.03 * min(sx, sy):
            parts.append(f"stretch {sx:.2f}× horizontally, {sy:.2f}× vertically")
        elif abs(scale - 1.0) >= 0.03:
            parts.append(f"scale {scale:.2f}×")
        if abs(tx) >= 3.0 or abs(ty) >= 3.0:
            parts.append(f"shift ({tx:+.0f}, {ty:+.0f} px)")
        desc = " · ".join(parts) if parts else "exact framing"
        note = f"Aligned for overlay ({desc}) — original unaltered PNGs"
        # SVG matrix(a b c d tx ty) = [M[0,0], M[1,0], M[0,1], M[1,1], M[0,2], M[1,2]]
        svg_matrix = [
            round(float(M[0, 0]), 5),
            round(float(M[1, 0]), 5),
            round(float(M[0, 1]), 5),
            round(float(M[1, 1]), 5),
            round(float(M[0, 2]), 2),
            round(float(M[1, 2]), 2),
        ]
        return {
            "ok": True,
            "zncc": round(best_cand["zncc"], 4),
            "id_zncc": round(id_zncc, 4),
            "inliers": best_cand["inliers"],
            "overlap_frac": round(best_cand["overlap_frac"], 3),
            "align": {
                "a_w": aw,
                "a_h": ah,
                "b_w": bw,
                "b_h": bh,
                "matrix": svg_matrix,
                "note": note,
                **({"homography": best_cand["H"]} if "H" in best_cand else {}),
            },
        }

    # If SIFT didn't find a strong match, only allow raw overlay if identity ZNCC is genuinely high (>= 0.72)
    if id_zncc >= 0.72 and matrix_sanity(M_id, aw, ah, bw, bh):
        svg_matrix = [round(aw / float(bw), 5), 0.0, 0.0, round(ah / float(bh), 5), 0.0, 0.0]
        return {
            "ok": True,
            "zncc": round(id_zncc, 4),
            "id_zncc": round(id_zncc, 4),
            "inliers": 0,
            "overlap_frac": 1.0,
            "align": {
                "a_w": aw,
                "a_h": ah,
                "b_w": bw,
                "b_h": bh,
                "matrix": svg_matrix,
                "note": "Aligned for overlay (same framing) — original unaltered PNGs",
            },
        }

    return {
        "ok": False,
        **diagnostics,
        "id_zncc": round(id_zncc, 4),
    }


def attach_color_match(res: dict[str, Any], img_a: np.ndarray, img_b: np.ndarray) -> None:
    if not res.get("ok"):
        return
    m = res["align"]["matrix"]
    M = np.array([[m[0], m[2], m[4]], [m[1], m[3], m[5]]], dtype=np.float64)
    align = res["align"].copy()
    if "homography" in align:
        M = np.reshape(align["homography"], (3, 3))
    else:
        M, _ = refine_subpixel_translation(img_a, img_b, M, max_shift=6.0)
        align["matrix"] = M.T.ravel().tolist()
    for key in ("local_warp", "blur_match", "shared_channels", "color_match", "shading_match", "diff_boxes", "edit_mask"):
        align.pop(key, None)
    align.update(estimate_photometric_steps(img_a, img_b, M))
    if errors := validate_image_compare_align(align):
        raise ValueError(", ".join(errors))
    res["align"] = align


def load_image(url: str) -> np.ndarray | None:
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:image/"):
        _, _, b64 = url.partition(",")
        if not b64:
            return None
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if url.startswith("http"):
        return download_image(url)
    return None


def compute_image_compare_align(url_a: str, url_b: str) -> dict[str, Any]:
    img_a = load_image(url_a)
    img_b = load_image(url_b)
    if img_a is None or img_b is None:
        return {"ok": False, "skip": "decode_failed"}
    res = estimate_alignment(img_a, img_b)
    attach_color_match(res, img_a, img_b)
    return res


def process_row(row: dict[str, Any], save_preview_dir: Path | None = None, photometric_only: bool = False) -> tuple[int, dict[str, Any]]:
    fid = row["id"]
    ic = row["ic"]
    url_a = ic.get("panel_a_url", "")
    url_b = ic.get("panel_b_url", "")
    if not (
        isinstance(url_a, str)
        and (url_a.startswith(("http", "data:image/")))
        and isinstance(url_b, str)
        and (url_b.startswith(("http", "data:image/")))
    ):
        return fid, {"ok": False, "skip": "unsupported_url"}
    try:
        img_a = load_image(url_a)
        img_b = load_image(url_b)
        if img_a is None or img_b is None:
            return fid, {"ok": False, "skip": "decode_failed"}
        original = ic.get("align")
        if photometric_only or original is not None:
            if errors := validate_image_compare_align(original):
                return fid, {"ok": False, "error": ", ".join(errors)}
            if img_a.shape[:2] != (original["a_h"], original["a_w"]) or img_b.shape[:2] != (original["b_h"], original["b_w"]):
                return fid, {"ok": False, "skip": "dimension_mismatch"}
        if photometric_only:
            res = {"ok": True, "align": original}
        else:
            res = estimate_alignment(img_a, img_b)
        attach_color_match(res, img_a, img_b)
        if original is not None:
            if not res["ok"]:
                return fid, {"ok": False, "skip": "retain_existing_alignment"}
            metrics = overlap_metrics(img_a, img_b, original, res["align"])
            if metrics is None:
                return fid, {"ok": False, "skip": "insufficient_overlap"}
            (full, trimmed), (new_full, new_trimmed) = metrics
            gain = trimmed - new_trimmed
            drops_isolation = "shared_channels" in original and "shared_channels" not in res["align"]
            if (gain < -0.001 or (new_full - full > 0.003 and gain < 0.010)
                    or (drops_isolation and new_full > full)):
                res.update(ok=False, skip="regression", align=original)
                new_full, new_trimmed = full, trimmed
            res["rms"] = (full, new_full)
            res["trimmed"] = (trimmed, new_trimmed)
        if save_preview_dir and res.get("ok"):
            save_preview_dir.mkdir(parents=True, exist_ok=True)
            m = res["align"]["matrix"]
            M = np.array([[m[0], m[2], m[4]], [m[1], m[3], m[5]]], dtype=np.float64)
            ah, aw = img_a.shape[:2]
            if "homography" in res["align"]:
                warped = cv2.warpPerspective(img_b, np.reshape(res["align"]["homography"], (3, 3)), (aw, ah))
            else:
                warped = cv2.warpAffine(img_b, M, (aw, ah))
            blend = cv2.addWeighted(img_a, 0.5, warped, 0.5, 0)
            cv2.imwrite(str(save_preview_dir / f"blend_{fid}.png"), blend)
        return fid, res
    except (OSError, ValueError, cv2.error, ArithmeticError, np.linalg.LinAlgError) as exc:
        return fid, {"ok": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", "--finding-ids", dest="ids", type=int, nargs="+", help="Optional specific finding IDs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Write results to Postgres")
    mode.add_argument("--dry-run", action="store_true", help="Report only (default when --apply is absent)")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N findings (evenly spread by id)")
    parser.add_argument("--workers", type=int, default=12)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--photometric-only", action="store_true", help="Refresh existing alignments across all verdicts")
    scope.add_argument("--missing-only", action="store_true", help="Only process findings missing align")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Save 50/50 blended previews")
    args = parser.parse_args()

    with connect() as conn, conn.cursor() as cur:
        if args.photometric_only:
            cur.execute(
                """
                SELECT id, evidence_json #> '{reader_brief,image_compare}' AS ic
                FROM findings
                WHERE evidence_json #> '{reader_brief,image_compare,align}' IS NOT NULL
                  AND evidence_json #> '{reader_brief,image_compare,align}' <> 'null'::jsonb
                  AND (%s::bigint[] IS NULL OR id = ANY(%s::bigint[]))
                ORDER BY id
                """,
                (args.ids, args.ids),
            )
        elif args.ids:
            cur.execute(
                """
                SELECT id, evidence_json->'reader_brief'->'image_compare' AS ic
                FROM findings
                WHERE id = ANY(%s)
                  AND evidence_json->'reader_brief'->'image_compare' IS NOT NULL
                ORDER BY id
                """,
                (args.ids,),
            )
        else:
            missing_clause = (
                "AND evidence_json->'reader_brief'->'image_compare'->'align' IS NULL"
                if args.missing_only
                else ""
            )
            cur.execute(
                f"""
                SELECT id, evidence_json->'reader_brief'->'image_compare' AS ic
                FROM findings
                WHERE effective_verdict = 'confirmed'
                  AND evidence_json->'reader_brief'->'image_compare' IS NOT NULL
                  {missing_clause}
                ORDER BY id
                """
            )
        rows = cur.fetchall()

    if args.limit and len(rows) > args.limit:
        step = len(rows) / args.limit
        rows = [rows[int(i * step)] for i in range(args.limit)]
    print(f"Loaded {len(rows)} image_compare findings", flush=True)
    results: dict[int, dict[str, Any]] = {}
    cv2.setNumThreads(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_row, r, args.preview_dir, args.photometric_only) for r in rows]
        for fut in concurrent.futures.as_completed(futs):
            fid, res = fut.result()
            results[fid] = res

    originals = {row["id"]: row["ic"] for row in rows}
    if args.photometric_only:
        valid = {fid: r["align"] for fid, r in results.items() if r["ok"]}
        changed = sorted(fid for fid in valid if valid[fid] != originals[fid]["align"])
        for fid, r in sorted(results.items()):
            if not r["ok"] and not (args.ids and "rms" in r):
                print(f"#{fid}: {r.get('skip') or r['error']}")
        for fid in args.ids or []:
            if fid not in results:
                print(f"#{fid}: no existing alignment")
            elif "rms" in results[fid]:
                a = results[fid]["align"]
                cm = a.get("color_match", {})
                rms = results[fid]["rms"]
                trimmed = results[fid]["trimmed"]
                delta = np.subtract(a["matrix"][4:], originals[fid]["align"]["matrix"][4:])
                status = results[fid].get("skip", "changed" if fid in changed else "unchanged")
                print(
                    f"#{fid}: {a.get('shared_channels', {}).get('note', 'all channels')}"
                    f" | {cm.get('note', 'no tone correction')}"
                    f" | shift ({delta[0]:+.5f}, {delta[1]:+.5f}) px | {status}"
                    f" | RMS {rms[0]:.6f} → {rms[1]:.6f} | trimmed95 {trimmed[0]:.6f} → {trimmed[1]:.6f}"
                )
        print(
            f"Total: {len(rows)} | Changed: {len(changed)} | Unchanged: {len(valid) - len(changed)}"
            f" | Skipped: {sum('skip' in r for r in results.values())}"
            f" | Errors: {sum('error' in r for r in results.values())}"
        )
        print(
            f"Shared channels: {sum('shared_channels' in a for a in valid.values())}"
            f" | Local warp: {sum('local_warp' in a for a in valid.values())}"
            f" | Blur match: {sum('blur_match' in a for a in valid.values())}"
            f" | Color match: {sum('color_match' in a for a in valid.values())}"
            f" | Gamma: {sum('gamma' in a.get('color_match', {}) for a in valid.values())}"
            f" | Edit mask: {sum('edit_mask' in a for a in valid.values())}"
            f" | Subpixel polish: {sum(valid[i]['matrix'] != originals[i]['align']['matrix'] for i in changed)}"
        )
        if not args.apply:
            print(f"Dry run: would update {len(changed)} rows")
            updated = changed
        else:
            updated = []
            with connect() as conn:
                for start in range(0, len(changed), 50):
                    with conn.transaction():
                        conn.execute("SET LOCAL statement_timeout = '120s'")
                        conn.execute("SELECT pg_advisory_xact_lock(99001)")
                        for fid in changed[start:start + 50]:
                            cursor = conn.execute(
                                """
                                UPDATE findings
                                SET evidence_json = jsonb_set(evidence_json, '{reader_brief,image_compare,align}', %s::jsonb, false)
                                WHERE id = %s AND evidence_json #> '{reader_brief,image_compare}' = %s::jsonb
                                """,
                                (json.dumps(valid[fid]), fid, json.dumps(originals[fid])),
                            )
                            if cursor.rowcount:
                                updated.append(fid)
                            else:
                                print(f"#{fid}: skipped concurrent change")
            print(f"Updated: {len(updated)} | Conflicts: {len(changed) - len(updated)}")
        if updated:
            before, after = np.mean([results[i]["rms"] for i in updated], axis=0)
            print(f"Mean overlap RMS on changed rows: {before:.6f} → {after:.6f}")
        return

    aligned_cnt = sum(1 for r in results.values() if r.get("ok"))
    hidden_cnt = sum(1 for r in results.values() if not r.get("ok") and not r.get("skip"))
    print(f"Aligned OK: {aligned_cnt} / {len(results)} | Unaligned (hide fade tab): {hidden_cnt}")

    colored = {fid: r["align"]["color_match"] for fid, r in results.items() if r.get("ok") and "color_match" in r["align"]}
    notes: dict[str, int] = {}
    for cm in colored.values():
        notes[cm["note"]] = notes.get(cm["note"], 0) + 1
    print(f"Color match: {len(colored)} / {aligned_cnt} aligned findings {notes}")
    if not args.apply:
        for fid, cm in sorted(colored.items())[:25]:
            print(f"  #{fid}: {cm['note']} {cm['fe_color_matrix']}")

    if args.ids:
        for fid in args.ids:
            print(fid, json.dumps(results.get(fid), indent=2))

    if args.apply:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(99001)")
                updated = 0
                for fid, res in sorted(results.items()):
                    if res.get("skip") or res.get("error"):
                        continue
                    if res.get("ok"):
                        cur.execute(
                            """
                            UPDATE findings
                            SET evidence_json = jsonb_set(
                                jsonb_set(
                                    evidence_json,
                                    '{reader_brief,image_compare,align}',
                                    %s::jsonb,
                                    true
                                ),
                                '{reader_brief,image_compare,overlay_aligned}',
                                'true'::jsonb,
                                true
                            )
                            WHERE id = %s AND evidence_json #> '{reader_brief,image_compare}' = %s::jsonb
                            """,
                            (json.dumps(res["align"]), fid, json.dumps(originals[fid])),
                        )
                    else:
                        cur.execute(
                            """
                            UPDATE findings
                            SET evidence_json = jsonb_set(
                                evidence_json #- '{reader_brief,image_compare,align}',
                                '{reader_brief,image_compare,overlay_aligned}',
                                'false'::jsonb,
                                true
                            )
                            WHERE id = %s AND evidence_json #> '{reader_brief,image_compare}' = %s::jsonb
                            """,
                            (fid, json.dumps(originals[fid])),
                        )
                    updated += cur.rowcount
            conn.commit()
        print(f"Committed alignment updates for {updated} findings.")


if __name__ == "__main__":
    main()
