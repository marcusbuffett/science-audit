from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "python"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from batch_scanner.detectors import _pdf_safe
from batch_scanner.detectors import visual_sift_forensics as visual
from batch_scanner.detectors.visual_forensics_v12 import extract_panels
from batch_scanner.image_embeddings import sift_features


def phash(gray):
    thumb = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    low = cv.dct(thumb.astype("f"))[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)), "big")


def _thumbnail(image):
    return cv.resize(image, (64, 64), interpolation=cv.INTER_AREA)


def _similar(a, b):
    return cv.norm(a, b, cv.NORM_L2) / np.sqrt(a.size) <= 3


def _raster(doc, xref):
    pix = fitz.Pixmap(doc, xref)
    if not pix.colorspace:
        return
    if pix.colorspace.n != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    return cv.cvtColor(
        np.frombuffer(pix.samples_mv, "B").reshape(pix.height, pix.width, 3),
        cv.COLOR_RGB2BGR,
    )


def _page_images(page, render):
    images = page.get_image_info()
    if any(i["width"] * i["height"] > 40_000_000 for i in images):
        warnings.warn(f"Skipping oversized image on page {page.number + 1}")
        return
    if images:
        images = page.get_image_info(xrefs=True)
    failed = False
    for item in images:
        xref = item["xref"]
        if not xref or min(item["width"], item["height"]) < 120:
            continue
        try:
            image = _raster(page.parent, xref)
        except (RuntimeError, ValueError, cv.error) as exc:
            warnings.warn(f"Cannot decode xref {xref}: {exc}")
            image = None
        if image is None:
            failed = True
        else:
            yield image, xref, item["bbox"]
    if not render:
        return
    caption = re.search(
        r"(?im)^\s*(?:supplementary\s+)?fig(?:ure)?\.?\s*S?\d", page.get_text()
    )
    large = [i for i in images if min(i["width"], i["height"]) >= 120]
    composite = (
        len(large) > 1
        or any(not i["xref"] or i.get("has-mask") for i in large)
        or (len(images) > 1 and (caption or len(images) >= 4))
    )
    if not (failed or composite or (caption and page.get_cdrawings())):
        return
    scale = min(3, 2400 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    rgb = np.frombuffer(pix.samples_mv, "B").reshape(pix.height, pix.width, 3)
    yield cv.cvtColor(rgb, cv.COLOR_RGB2BGR), None, tuple(page.rect)


def extract_supp_pdf_images(
    pdf, output_dir, *, render=True, max_pages=_pdf_safe.MAX_PDF_PAGES
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    by_sha = {}
    by_hash = {}
    try:
        with fitz.open(pdf) as doc:
            _pdf_safe.disable_struct_tree(doc)
            if len(doc) > max_pages:
                warnings.warn(f"Scanning only {max_pages} of {len(doc)} pages")
            for page in doc.pages(stop=min(max_pages, len(doc))):
                if not _pdf_safe.page_stream_safe(page):
                    warnings.warn(f"Skipping dense PDF page {page.number + 1}")
                    continue
                for image, xref, bbox in _page_images(page, render):
                    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                    if min(gray.shape) < 120 or cv.meanStdDev(gray)[1].item() < 4:
                        continue
                    if xref is None and np.mean(gray < 245) < 0.01:
                        continue
                    png = cv.imencode(".png", image)[1]
                    sha = hashlib.sha256(png).hexdigest()
                    key = phash(gray)
                    thumb = _thumbnail(image)
                    record = by_sha.get(sha)
                    if record is None:
                        record = next(
                            (r for t, r in by_hash.get(key, []) if _similar(t, thumb)),
                            None,
                        )
                    if record is None:
                        path = (
                            output
                            / f"{Path(pdf).stem}-p{page.number + 1}-{xref or 'render'}-{sha[:12]}.png"
                        )
                        path.write_bytes(png.tobytes())
                        record = {
                            "path": str(path),
                            "sha256": sha,
                            "phash": f"{key:016x}",
                            "placements": [],
                        }
                        records.append(record)
                        by_hash.setdefault(key, []).append((thumb, record))
                    by_sha[sha] = record
                    placement = {
                        "pdf": str(pdf),
                        "page": page.number + 1,
                        "xref": xref,
                        "bbox": bbox,
                        "sha256": sha,
                    }
                    if placement not in record["placements"]:
                        record["placements"].append(placement)
    finally:
        _pdf_safe.shrink_store()
    return records


def panels(image):
    h, w = image.shape[:2]
    if min(w, h) < 64:
        return
    yield (0, 0, w, h), image
    for box, crop in extract_panels(image, min_side=64):
        if box[2] * box[3] < 0.9 * w * h:
            yield box, crop


def working_panel(crop):
    scale = min(1, 960 / max(crop.shape[:2]))
    if scale < 1:
        return cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return crop


def describe(tile):
    gray = visual.sift.plane(tile)
    xy, bins = sift_features(gray, limit=512, mask=visual.overlay_mask(tile))
    return gray, xy, bins


def scan_supp_pdf_images(records, main_figures=()):
    sources = {r["path"]: r["placements"] for r in records}
    hits = []
    features = []
    for name, placements in sources.items():
        if len(placements) > 1:
            hits.append(
                {"rule": "repeated_raster", "path": name, "placements": placements}
            )
    for name in [*sources, *map(str, main_figures)]:
        image = visual.sift.fields.decode(name)
        for box, crop in panels(image):
            tile = working_panel(crop)
            gray, xy, bins = describe(tile)
            if gray.std() < 4:
                continue
            item = visual.sift.Features(name, box, xy, bins.astype("f"))
            features.append((item, tile, phash(gray), _thumbnail(tile)))
    for (a, left, ha, ta), (b, right, hb, tb) in combinations(features, 2):
        if a.path not in sources:
            continue
        pos = {"a": [a.path, a.box], "b": [b.path, b.box]}
        if not visual.sift.distinct_regions(pos):
            continue
        if a.path != b.path and any(
            x["pdf"] == y["pdf"]
            and x["page"] == y["page"]
            and (x["xref"] is None or y["xref"] is None)
            for x in sources[a.path]
            for y in sources.get(b.path, ())
        ):
            continue
        distance = (ha ^ hb).bit_count()
        if distance <= 4 and _similar(ta, tb):
            hits.append(dict(rule="phash_overlap", distance=distance, **pos))
        elif result := visual.compare(a, b, left, right):
            matrix = np.asarray(result["matrix"])
            depth = matrix[2] @ [right.shape[1] / 2, right.shape[0] / 2, 1]
            result["mirror"] = bool(np.linalg.det(matrix) * depth < 0)
            hits.append(
                dict(
                    rule="sift_overlap",
                    **pos,
                    **result,
                    shape_a=left.shape[:2],
                    shape_b=right.shape[:2],
                )
            )
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--main", nargs="+", type=Path, default=[])
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--max-pages", type=int, default=_pdf_safe.MAX_PDF_PAGES)
    args = parser.parse_args()
    images = extract_supp_pdf_images(
        args.pdf, args.output_dir, render=not args.no_render, max_pages=args.max_pages
    )
    report = {"images": images}
    if args.scan or args.main:
        report["matches"] = scan_supp_pdf_images(images, args.main)
    print(json.dumps(report))
