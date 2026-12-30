#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2", "requests>=2.31", "pillow>=10.0", "openpyxl>=3.1", "pymupdf>=1.24", "lxml>=5.0"]
# ///
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import openpyxl
import pymupdf
import requests
from lxml import etree
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_db import connect

S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
CODEX_BIN = shutil.which("codex") or str(Path.home() / ".bun" / "bin" / "codex")
CODEX_HOME = Path("/home/marcus/projects/science-audit/data_tmp/worker_pool/codex_home")
EMPTY_WORKDIR = Path("/tmp/prescreen_empty_workdir")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
BOOK_EXTS = {".xlsx", ".xls", ".csv", ".tsv"}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_false_positive": {"type": "boolean"},
        "fp_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "category": {
            "type": "string",
            "enum": [
                "benign_channel_merge",
                "benign_zoom_inset",
                "benign_schematic_or_diagram",
                "benign_grid_or_plot_chrome",
                "benign_timelapse_or_same_subject",
                "benign_shared_control",
                "benign_derived_or_normalized_data",
                "benign_axis_or_metadata",
                "suspicious_or_uncertain",
            ],
        },
        "reason": {"type": "string"},
    },
    "required": ["is_false_positive", "fp_confidence", "category", "reason"],
    "additionalProperties": False,
}

SYSTEM_INSTRUCTIONS = """You are a conservative pre-screener for scientific integrity leads.
Your ONLY job is to filter out OBVIOUS, UNAMBIGUOUS false positives BEFORE an expensive full forensic auditor investigates.

CRITICAL ASYMMETRY RULE:
- Missing a genuine anomaly is 50x worse than letting a false positive through.
- Unless you are essentially 100% certain the flagged match has a clear, benign explanation directly visible in the attached figure labels, caption, or spreadsheet headers/formulas/context, you MUST set is_false_positive=false (or keep fp_confidence well below 0.90) so a full auditor investigates.
- NEVER guess or invent a benign explanation when panel labels are missing, cut off, illegible, or indicate different experimental conditions/groups/treatments/timepoints.
- Do NOT run any shell commands or tools; decide strictly from the evidence provided below and the attached image(s).

Clear FALSE POSITIVES (eligible for is_false_positive=true with high fp_confidence >= 0.90):
1. benign_channel_merge: Single-channel fluorescence panel (e.g., DAPI/Hoechst/GFP/RFP) matched against its own explicitly labeled Merge/Overlay/Composite panel for the SAME experimental condition/field (or two channels of the same multi-channel field). Watch out: if the matched patch/panel is between TWO DIFFERENT conditions/rows/treatments (e.g., Control vs. Treated, WT vs. KO), that is SUSPICIOUS — do NOT dismiss!
2. benign_zoom_inset: Explicitly boxed/indicated magnified inset or close-up of the exact same sample/panel.
3. benign_schematic_or_diagram: Cartoons, flowcharts, Venn diagram outlines, anatomical/brain/MRI atlases or methods diagrams reusing a template background with different annotations, 3D molecular ribbons or docking views of the SAME target receptor bound to different ligands, graphical abstracts.
4. benign_grid_or_plot_chrome: Regular microwell grids, periodic microarray spots, crystal/atomic lattices, regular heatmap/KDE/confusion-matrix bin grids or dashed equality diagonals, repeated chart axes/markers/reference lines/scale bars/panel text labels rather than biological specimen duplication.
5. benign_timelapse_or_same_subject: Explicitly labeled sequential time-lapse or longitudinal frames of the exact same cell/retina/specimen where static background features persist.
6. benign_shared_control: Explicitly disclosed shared control or loading control across panels as stated in the caption/legend.
7. benign_derived_or_normalized_data: Spreadsheet match explained by disclosed formulas, standard normalization (delta-Ct, blank subtraction, z-score, fold-change, ratio-vs-fold-change, 95% CI midpoint around an estimate, cumulative/ranked/sorted summaries, stacked plotting offsets, unit conversion), or nested/filtered subsets of the same table.
8. benign_axis_or_metadata: Shared X-axis coordinates (time, wavelength, m/z, potential, genomic position, bin edges), ID/catalog/annotation keys, or metadata columns ONLY WHEN experimental measurement columns are NOT also cloned across the same blocks. (Check other_examples: if measurement columns like intensity, coverage, score, count, or expression ALSO match identically across distinct experimental groups, set is_false_positive=false!)

MUST INVESTIGATE (set is_false_positive=false, category="suspicious_or_uncertain"):
- Same microscopy image, blot band, or cell/colony patch appearing under DIFFERENT experimental groups, treatments, doses, genotypes, cell lines, or timepoints without explicit disclosure.
- A single-channel cell/patch stamp duplicated across two distinct panels or conditions.
- Unexplained duplicated, shifted, scaled, or edited measurement blocks across distinct experimental groups/replicates in Source Data.
- Any case where labels are ambiguous or you are not >90% certain it is benign.

Return ONLY valid JSON matching the required schema."""


def strip_asset_prefix(name: str) -> str:
    return re.sub(r"^\d+-", "", Path(str(name)).name)


def list_s3_prefix(pmcid: str, s3_key: str | None) -> list[tuple[str, int]]:
    prefix = ""
    if s3_key and "/" in s3_key:
        p0 = s3_key.split("/")[0]
        if re.fullmatch(rf"{re.escape(pmcid)}\.\d+", p0):
            prefix = p0 + "/"
    if not prefix:
        prefix = pmcid + "."
    params: dict[str, Any] = {"list-type": 2, "prefix": prefix}
    versions: dict[int, list[tuple[str, int]]] = {}
    sess = requests.Session()
    try:
        while True:
            r = sess.get(S3_BASE, params=params, timeout=15)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            for item in root.findall("{*}Contents"):
                k = item.findtext("{*}Key") or ""
                sz = int(item.findtext("{*}Size") or 0)
                m = re.match(rf"{re.escape(pmcid)}\.(\d+)/", k)
                if m:
                    versions.setdefault(int(m.group(1)), []).append((k, sz))
            tok = root.findtext("{*}NextContinuationToken")
            if not tok:
                break
            params["continuation-token"] = tok
    finally:
        sess.close()
    if not versions:
        return []
    return versions[max(versions)]


def download_s3_key(key: str, dest: Path, max_bytes: int = 80 << 20) -> Path:
    url = S3_BASE + urllib.parse.quote(key)
    with requests.get(url, stream=True, timeout=(6, 30)) as r:
        r.raise_for_status()
        written = 0
        with dest.open("wb") as fh:
            for chunk in r.iter_content(1 << 17):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"Asset exceeds {max_bytes} bytes")
                fh.write(chunk)
    return dest


def parse_pmc_xml(xml_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "title": "",
        "journal": "",
        "year": "",
        "abstract": "",
        "data_availability": "",
        "captions": {},
        "fig_labels": {},
        "paragraphs": [],
    }
    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        tree = etree.parse(str(xml_path), parser)
        root = tree.getroot()
    except Exception:
        return out

    def txt(el) -> str:
        return " ".join("".join(el.itertext()).split())

    title_el = root.find(".//article-title")
    if title_el is not None:
        out["title"] = txt(title_el)[:400]
    j_el = root.find(".//journal-title")
    if j_el is not None:
        out["journal"] = txt(j_el)[:120]
    y_el = root.find(".//pub-date/year")
    if y_el is not None:
        out["year"] = txt(y_el)[:10]
    abs_el = root.find(".//abstract")
    if abs_el is not None:
        out["abstract"] = txt(abs_el)[:1400]

    for sec in root.xpath(".//sec | .//notes"):
        sec_t = (sec.get("sec-type") or "").lower()
        head = " ".join(txt(h) for h in sec.findall("./title")).lower()
        if "data" in sec_t or "data availability" in head or "supplementary" in head:
            snippet = txt(sec)[:1000]
            if snippet:
                out["data_availability"] = (out["data_availability"] + "\n" + snippet).strip()[:1600]

    for fig in root.findall(".//fig"):
        label = txt(fig.find("label")) if fig.find("label") is not None else ""
        cap = txt(fig.find("caption")) if fig.find("caption") is not None else ""
        full_cap = f"{label}: {cap}".strip(": ")
        for g in fig.findall(".//graphic"):
            href = ""
            for k, v in g.attrib.items():
                if k.endswith("href"):
                    href = v
                    break
            if href:
                stem = Path(href).stem.lower()
                out["captions"][stem] = full_cap[:2400]
                out["fig_labels"][stem] = label
        if label:
            out["captions"][label.lower()] = full_cap[:2400]

    for sm in root.findall(".//supplementary-material"):
        label = txt(sm.find("label")) if sm.find("label") is not None else ""
        cap = txt(sm.find("caption")) if sm.find("caption") is not None else ""
        full_cap = f"{label}: {cap}".strip(": ")
        href = ""
        for k, v in sm.attrib.items():
            if k.endswith("href"):
                href = v
                break
        for el in sm.findall(".//media"):
            for k, v in el.attrib.items():
                if k.endswith("href"):
                    href = v
                    break
        if href and full_cap:
            out["captions"][Path(href).name.lower()] = full_cap[:1500]
            out["captions"][Path(href).stem.lower()] = full_cap[:1500]

    for p in root.findall(".//body//p"):
        t = txt(p)
        if len(t) >= 40:
            out["paragraphs"].append(t)
    return out


def find_relevant_paragraphs(paragraphs: list[str], needles: list[str], max_chars: int = 2000) -> str:
    clean_needles = [n.lower() for n in needles if n and len(n) >= 3]
    if not clean_needles:
        return ""
    matched = []
    used = 0
    for p in paragraphs:
        pl = p.lower()
        if any(n in pl for n in clean_needles):
            chunk = p[:700]
            if used + len(chunk) > max_chars:
                break
            matched.append(chunk)
            used += len(chunk)
    return "\n\n".join(matched)


def extract_hit_fields(hit: dict[str, Any]) -> dict[str, Any]:
    ev = hit.get("evidence_json") or {}
    nested_ev = ev.get("evidence") if isinstance(ev.get("evidence"), dict) else {}
    nested_ej = ev.get("evidence_json") if isinstance(ev.get("evidence_json"), dict) else {}
    merged = {**ev, **nested_ev, **nested_ej}
    if "a" not in merged and isinstance(merged.get("assets"), list) and isinstance(merged.get("xywh"), list):
        assets = merged["assets"]
        xywh = merged["xywh"]
        if len(assets) >= 2 and len(xywh) >= 2 and isinstance(xywh[0], list) and isinstance(xywh[1], list):
            merged["a"] = [assets[0], xywh[0]]
            merged["b"] = [assets[1], xywh[1]]
    return merged


def is_image_hit(scanner_name: str, ev: dict[str, Any]) -> bool:
    if any(
        tok in scanner_name
        for tok in (
            "sift_overlap",
            "batch_v21/",
            "batch_v12/",
            "batch_v13/",
            "cross_paper_image_reuse",
            "vertical_splice",
            "facs_constellation",
            "sub_band_clone",
            "panel_reuse",
            "fluorescence",
            "peripheral_peaks",
            "blot_speckle",
            "blot_rectangular_patch_mask",
        )
    ):
        return True
    a = ev.get("a")
    if isinstance(a, list) and len(a) == 2 and isinstance(a[0], str) and isinstance(a[1], list) and len(a[1]) == 4:
        return Path(a[0]).suffix.lower() in IMAGE_EXTS
    return False


def draw_annotated_figure(img: Image.Image, boxes: list[tuple[list[int], str, tuple[int, int, int]]], max_side: int = 1600) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(rgb)
    for box, tag, color in boxes:
        x, y, bw, bh = [int(round(v * scale)) for v in box]
        pad = 3
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(rgb.width - 1, x + max(bw, 6) + pad), min(rgb.height - 1, y + max(bh, 6) + pad)
        for t in range(3):
            draw.rectangle([max(0, x0 - t), max(0, y0 - t), min(rgb.width - 1, x1 + t), min(rgb.height - 1, y1 + t)], outline=color)
        tx = max(2, x0)
        ty = max(2, y0 - 16)
        draw.rectangle([tx - 1, ty - 1, tx + 8 * len(tag) + 4, ty + 13], fill=(0, 0, 0))
        draw.text((tx + 2, ty + 1), tag, fill=color)
    return rgb


def build_crop_comparison(img_a: Image.Image, box_a: list[int], img_b: Image.Image, box_b: list[int]) -> Image.Image:
    rgb_a = img_a.convert("RGB")
    rgb_b = img_b.convert("RGB")

    def make_pair(rgb: Image.Image, box: list[int], color: tuple[int, int, int], label: str) -> tuple[Image.Image, Image.Image]:
        x, y, bw, bh = [int(v) for v in box]
        bw, bh = max(bw, 8), max(bh, 8)
        cx0, cy0 = max(0, x), max(0, y)
        cx1, cy1 = min(rgb.width, x + bw), min(rgb.height, y + bh)
        tight = rgb.crop((cx0, cy0, max(cx0 + 1, cx1), max(cy0 + 1, cy1)))
        target = 340
        sc = target / max(tight.width, tight.height)
        tight_r = tight.resize((max(1, int(tight.width * sc)), max(1, int(tight.height * sc))), Image.Resampling.BICUBIC)

        pad_x = max(80, int(bw * 1.4))
        pad_y = max(80, int(bh * 1.4))
        px0, py0 = max(0, x - pad_x), max(0, y - pad_y)
        px1, py1 = min(rgb.width, x + bw + pad_x), min(rgb.height, y + bh + pad_y)
        ctx = rgb.crop((px0, py0, max(px0 + 1, px1), max(py0 + 1, py1))).copy()
        d = ImageDraw.Draw(ctx)
        rx0, ry0 = x - px0, y - py0
        for t in range(2):
            d.rectangle([max(0, rx0 - t), max(0, ry0 - t), min(ctx.width - 1, rx0 + bw + t), min(ctx.height - 1, ry0 + bh + t)], outline=color)
        sc2 = 380 / max(ctx.width, ctx.height)
        ctx_r = ctx.resize((max(1, int(ctx.width * sc2)), max(1, int(ctx.height * sc2))), Image.Resampling.LANCZOS)
        return tight_r, ctx_r

    ta, ca = make_pair(rgb_a, box_a, (0, 230, 255), "A")
    tb, cb = make_pair(rgb_b, box_b, (255, 60, 220), "B")

    pad = 16
    top_h = max(ta.height, tb.height) + 24
    bot_h = max(ca.height, cb.height) + 24
    col1_w = max(ta.width, ca.width)
    col2_w = max(tb.width, cb.width)
    canvas = Image.new("RGB", (col1_w + col2_w + pad * 3, top_h + bot_h + pad * 3), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, pad), "TIGHT CROP A (cyan)", fill=(0, 230, 255))
    canvas.paste(ta, (pad, pad + 20))
    draw.text((pad * 2 + col1_w, pad), "TIGHT CROP B (magenta)", fill=(255, 60, 220))
    canvas.paste(tb, (pad * 2 + col1_w, pad + 20))

    y_bot = pad * 2 + top_h
    draw.text((pad, y_bot), "CONTEXT AROUND A (cyan box)", fill=(0, 230, 255))
    canvas.paste(ca, (pad, y_bot + 20))
    draw.text((pad * 2 + col1_w, y_bot), "CONTEXT AROUND B (magenta box)", fill=(255, 60, 220))
    canvas.paste(cb, (pad * 2 + col1_w, y_bot + 20))
    return canvas


def extract_workbook_context(book_paths: dict[str, Path], ev: dict[str, Any]) -> str:
    sections: list[str] = []

    def col_to_idx(col_ref: Any) -> int | None:
        if isinstance(col_ref, int) and col_ref >= 1:
            return col_ref
        if isinstance(col_ref, str):
            s = col_ref.strip()
            if s.isdigit() and int(s) >= 1:
                return int(s)
            if re.fullmatch(r"[A-Za-z]{1,3}", s):
                n = 0
                for ch in s.upper():
                    n = n * 26 + (ord(ch) - ord("A") + 1)
                return n
        return None

    def collect_sheet_hints() -> dict[str, dict[str, Any]]:
        hints: dict[str, dict[str, Any]] = {}

        def add_hint(sheet: str | None, col_ref: Any = None, row_range: list[int] | None = None, header: str | None = None):
            if not sheet or not isinstance(sheet, str):
                return
            h = hints.setdefault(sheet, {"cols": set(), "headers": set(), "ranges": []})
            ci = col_to_idx(col_ref)
            if ci:
                h["cols"].add(ci)
            if header and isinstance(header, str):
                h["headers"].add(header.strip().lower())
            if row_range and len(row_range) == 2:
                try:
                    h["ranges"].append((max(1, int(row_range[0])), max(1, int(row_range[1]))))
                except (TypeError, ValueError):
                    pass

        for key_name, rr_key in (("a", "rows_a"), ("b", "rows_b")):
            ref = ev.get(key_name)
            if isinstance(ref, list) and len(ref) >= 2 and isinstance(ref[0], str):
                hdr = ref[2] if len(ref) >= 3 and isinstance(ref[2], str) else None
                rr = ev.get(rr_key) or ev.get("rows")
                if not rr and len(ref) >= 5 and isinstance(ref[3], int) and isinstance(ref[4], int):
                    rr = [ref[3], ref[4]]
                add_hint(ref[0], ref[1], rr, hdr)

        sheet_direct = ev.get("sheet")
        if isinstance(sheet_direct, str):
            add_hint(sheet_direct, ev.get("col") or ev.get("column"), ev.get("rows"), ev.get("header"))
            for c in ev.get("cols") or ev.get("columns") or []:
                add_hint(sheet_direct, c, ev.get("rows"))

        examples = ev.get("examples")
        if isinstance(examples, list) and examples and isinstance(sheet_direct or (ev.get("a")[0] if isinstance(ev.get("a"), list) else None), str):
            sh = sheet_direct or ev["a"][0]
            ex_rows = []
            for ex in examples[:10]:
                if isinstance(ex, list) and len(ex) >= 2 and isinstance(ex[0], int) and isinstance(ex[1], int):
                    ex_rows.append(ex[0])
                    add_hint(sh, ex[1])
                    if len(ex) >= 5 and isinstance(ex[3], int) and isinstance(ex[4], int):
                        ex_rows.append(ex[3])
                        add_hint(sh, ex[4])
            if ex_rows:
                add_hint(sh, None, [min(ex_rows), max(ex_rows)])

        for oe in (ev.get("other_examples") or [])[:6]:
            if not isinstance(oe, dict):
                continue
            for kn, rk in (("a", "rows_a"), ("b", "rows_b")):
                ref = oe.get(kn)
                if isinstance(ref, list) and len(ref) >= 2 and isinstance(ref[0], str):
                    add_hint(ref[0], ref[1], oe.get(rk))
        return hints

    sheet_hints = collect_sheet_hints()

    def summarize_sheet(wb_val, wb_f, sheet_name: str, hint: dict[str, Any], label: str):
        if sheet_name not in wb_val.sheetnames:
            return
        ws_v = wb_val[sheet_name]
        ws_f = wb_f[sheet_name] if wb_f and sheet_name in wb_f.sheetnames else None

        # Read top 6 rows broadly (up to 40 cols) to resolve any header-name hints too.
        top_rows: dict[int, tuple] = {}
        for idx, row in enumerate(ws_v.iter_rows(min_row=1, max_row=6, max_col=45, values_only=True), 1):
            top_rows[idx] = row

        cols_set: set[int] = set(range(1, 5))
        cols_set.update(hint["cols"])
        if hint["headers"]:
            for row in top_rows.values():
                for ci, val in enumerate(row, 1):
                    if val is not None and str(val).strip().lower() in hint["headers"]:
                        cols_set.add(ci)
        for ci in list(hint["cols"])[:4]:
            if ci > 1:
                cols_set.add(ci - 1)
            cols_set.add(ci + 1)
        cols_to_show = sorted(c for c in cols_set if 1 <= c <= 60)[:14]
        max_c = max(cols_to_show) if cols_to_show else 12

        wanted_rows: set[int] = set(range(1, 7))
        ranges = hint["ranges"] or [(1, 20)]
        for r0, r1 in ranges[:4]:
            # Include 5 context rows right ABOVE each flagged block to capture stacked table/sample headers!
            wanted_rows.update(range(max(1, r0 - 5), min(r1 + 1, r0 + 14)))
            if r1 > r0 + 14:
                wanted_rows.update(range(max(r0 + 14, r1 - 2), r1 + 1))
        max_needed_row = min(max(wanted_rows), 25000)
        wanted_rows = {r for r in wanted_rows if r <= max_needed_row}

        val_rows: dict[int, tuple] = {}
        for idx, row in enumerate(ws_v.iter_rows(min_row=1, max_row=max_needed_row, max_col=max_c, values_only=True), 1):
            if idx in wanted_rows:
                val_rows[idx] = row
        form_rows: dict[int, tuple] = {}
        if ws_f is not None:
            for idx, row in enumerate(ws_f.iter_rows(min_row=1, max_row=max_needed_row, max_col=max_c, values_only=True), 1):
                if idx in wanted_rows:
                    form_rows[idx] = row

        def col_letter(n: int) -> str:
            s = ""
            while n > 0:
                n, rem = divmod(n - 1, 26)
                s = chr(65 + rem) + s
            return s

        lines = [f"[{label}] Sheet={sheet_name!r} (rows={ws_v.max_row}, cols={ws_v.max_column}, shown_cols={[col_letter(c) for c in cols_to_show]})"]
        lines.append("  Top header rows (1..6):")
        for r in range(1, 7):
            row_v = val_rows.get(r)
            if not row_v:
                continue
            vals = [f"{col_letter(c)}={repr(row_v[c - 1])[:40]}" for c in cols_to_show if c - 1 < len(row_v) and row_v[c - 1] is not None]
            if vals:
                lines.append(f"    r{r}: " + " | ".join(vals))

        for r0, r1 in ranges[:3]:
            block_rows = sorted(r for r in wanted_rows if max(7, r0 - 5) <= r <= r1)
            if not block_rows:
                continue
            lines.append(f"  Context + flagged rows around ({r0}..{r1}):")
            for r in block_rows:
                row_v = val_rows.get(r)
                if not row_v:
                    continue
                row_f = form_rows.get(r)
                parts = []
                for c in cols_to_show:
                    if c - 1 >= len(row_v):
                        continue
                    v = row_v[c - 1]
                    f = row_f[c - 1] if (row_f and c - 1 < len(row_f)) else None
                    if isinstance(f, str) and f.startswith("="):
                        parts.append(f"{col_letter(c)}={repr(v)[:24]} [={f[1:38]}]")
                    elif v is not None:
                        parts.append(f"{col_letter(c)}={repr(v)[:32]}")
                if parts:
                    lines.append(f"    r{r}: " + " | ".join(parts))
        sections.append("\n".join(lines))

    for tag, path in list(book_paths.items())[:2]:
        ext = path.suffix.lower()
        if ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else ","
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    rows = list(csv.reader(fh, delimiter=delim))[:30]
                lines = [f"[CSV {path.name}] ({len(rows)} preview rows):"]
                for i, row in enumerate(rows, 1):
                    lines.append(f"  r{i}: " + " | ".join(cell[:35] for cell in row[:10]))
                sections.append("\n".join(lines))
            except Exception:
                pass
        elif ext == ".xlsx":
            try:
                if path.stat().st_size > 35 << 20:
                    sections.append(f"(Workbook {path.name} is {path.stat().st_size/1e6:.1f} MB; preview skipped)")
                    continue
                wb_val = openpyxl.load_workbook(path, data_only=True, read_only=True)
                wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
                sections.append(f"Workbook {path.name} sheets: {wb_val.sheetnames[:25]}")
                shown = 0
                for sh_name, hint in sheet_hints.items():
                    if sh_name in wb_val.sheetnames:
                        summarize_sheet(wb_val, wb_f, sh_name, hint, f"{path.name}")
                        shown += 1
                if not shown and wb_val.sheetnames:
                    summarize_sheet(wb_val, wb_f, wb_val.sheetnames[0], {"cols": set(), "headers": set(), "ranges": [(1, 20)]}, f"{path.name}")
                wb_val.close()
                wb_f.close()
            except Exception as exc:
                sections.append(f"(Could not inspect {path.name}: {exc})")

    return "\n\n".join(sections)[:11000]


def build_evidence_pack(hit: dict[str, Any], workdir: Path) -> tuple[str, list[Path], dict[str, Any]]:
    pmcid = hit["paper_id"]
    scanner_name = hit["scanner_name"]
    ev = extract_hit_fields(hit)
    img_mode = is_image_hit(scanner_name, ev)
    meta_info: dict[str, Any] = {"mode": "image" if img_mode else "tabular", "fetch_sec": 0.0}

    t0 = time.monotonic()
    objs = list_s3_prefix(pmcid, hit.get("s3_key")) if pmcid.startswith("PMC") else []
    by_name = {Path(k).name.lower(): (k, sz) for k, sz in objs}

    xml_info: dict[str, Any] = {"title": hit.get("title") or "", "journal": hit.get("journal") or "", "year": str(hit.get("year") or ""), "abstract": "", "data_availability": "", "captions": {}, "fig_labels": {}, "paragraphs": []}
    for k, sz in objs:
        if k.lower().endswith((".xml", ".nxml")) and sz < 30_000_000:
            xml_path = download_s3_key(k, workdir / "article.xml")
            xml_info = parse_pmc_xml(xml_path)
            break

    attached_images: list[Path] = []
    extra_text_blocks: list[str] = []
    caption_blocks: list[str] = []
    search_needles: list[str] = []

    if img_mode:
        a = ev.get("a")
        b = ev.get("b")
        if isinstance(a, list) and len(a) == 2 and isinstance(b, list) and len(b) == 2:
            raw_a, box_a = str(a[0]), a[1]
            raw_b, box_b = str(b[0]), b[1]
            name_a = strip_asset_prefix(raw_a)
            name_b = strip_asset_prefix(raw_b)

            if "supp_pdf_sift_overlap" in scanner_name or "-p" in name_a and "-render-" in name_a:
                # Supplementary PDF page match: extract stem before -p<N>-
                def resolve_pdf_page(raw_name: str, tag: str) -> tuple[Path | None, str]:
                    m = re.match(r"^(.*?)-p(\d+)-", strip_asset_prefix(raw_name), re.I)
                    if not m:
                        return None, ""
                    stem, page_no = m.group(1).lower(), int(m.group(2))
                    for fn, (k, sz) in by_name.items():
                        if fn.endswith(".pdf") and Path(fn).stem.lower() == stem and sz < 50_000_000:
                            pdf_p = workdir / fn
                            if not pdf_p.exists():
                                download_s3_key(k, pdf_p)
                            doc = pymupdf.open(str(pdf_p))
                            if 1 <= page_no <= len(doc):
                                page = doc[page_no - 1]
                                ptxt = page.get_text()[:1200]
                                pix = page.get_pixmap(dpi=150, alpha=False)
                                out_img = workdir / f"supp_{tag}_p{page_no}.png"
                                pix.save(str(out_img))
                                doc.close()
                                return out_img, f"Supp PDF {fn} page {page_no} text:\n{ptxt}"
                            doc.close()
                    return None, ""

                p_a, txt_a = resolve_pdf_page(raw_a, "A")
                p_b, txt_b = resolve_pdf_page(raw_b, "B")
                if p_a:
                    attached_images.append(p_a)
                if p_b and p_b != p_a:
                    attached_images.append(p_b)
                if txt_a:
                    extra_text_blocks.append(txt_a)
                if txt_b and txt_b != txt_a:
                    extra_text_blocks.append(txt_b)
            else:
                def fetch_fig(fname: str) -> Path | None:
                    fl = fname.lower()
                    if fl in by_name:
                        return download_s3_key(by_name[fl][0], workdir / fname)
                    stem = Path(fl).stem
                    for fn, (k, sz) in by_name.items():
                        if Path(fn).stem == stem and Path(fn).suffix.lower() in IMAGE_EXTS:
                            return download_s3_key(k, workdir / fn)
                    return None

                fa = fetch_fig(name_a)
                fb = fa if name_a.lower() == name_b.lower() else fetch_fig(name_b)
                if fa and fb:
                    im_a = Image.open(fa)
                    im_b = im_a if fa == fb else Image.open(fb)
                    if fa == fb:
                        ann = draw_annotated_figure(im_a, [(box_a, "A", (0, 230, 255)), (box_b, "B", (255, 60, 220))])
                        p_full = workdir / "full_figure_AB.png"
                        ann.save(p_full, optimize=True)
                        attached_images.append(p_full)
                    else:
                        ann_a = draw_annotated_figure(im_a, [(box_a, "A", (0, 230, 255))])
                        ann_b = draw_annotated_figure(im_b, [(box_b, "B", (255, 60, 220))])
                        p_fa = workdir / "full_figure_A.png"
                        p_fb = workdir / "full_figure_B.png"
                        ann_a.save(p_fa, optimize=True)
                        ann_b.save(p_fb, optimize=True)
                        attached_images.extend([p_fa, p_fb])
                    crops = build_crop_comparison(im_a, box_a, im_b, box_b)
                    p_crops = workdir / "crops_AB.png"
                    crops.save(p_crops, optimize=True)
                    attached_images.append(p_crops)

                for stem in {Path(name_a).stem.lower(), Path(name_b).stem.lower()}:
                    if stem in xml_info["captions"]:
                        caption_blocks.append(f"Caption ({stem}): {xml_info['captions'][stem]}")
                    if stem in xml_info["fig_labels"] and xml_info["fig_labels"][stem]:
                        search_needles.append(xml_info["fig_labels"][stem])
    else:
        wanted_books: dict[str, Path] = {}
        for key_name in ("asset", "asset_a", "asset_b", "file"):
            val = ev.get(key_name)
            if isinstance(val, str):
                clean = strip_asset_prefix(val).lower()
                if clean in by_name and Path(clean).suffix.lower() in BOOK_EXTS and clean not in wanted_books:
                    wanted_books[clean] = download_s3_key(by_name[clean][0], workdir / clean)
                if clean in xml_info["captions"]:
                    caption_blocks.append(f"Supplement caption ({clean}): {xml_info['captions'][clean]}")
                search_needles.append(Path(clean).stem)
        if not wanted_books:
            for fn, (k, sz) in by_name.items():
                if Path(fn).suffix.lower() in BOOK_EXTS and sz < 30_000_000:
                    wanted_books[fn] = download_s3_key(k, workdir / fn)
                    if len(wanted_books) >= 2:
                        break
        if wanted_books:
            extra_text_blocks.append(extract_workbook_context(wanted_books, ev))

    meta_info["fetch_sec"] = round(time.monotonic() - t0, 2)
    meta_info["num_images"] = len(attached_images)

    rel_paras = find_relevant_paragraphs(xml_info["paragraphs"], search_needles)
    compact_ev = {k: v for k, v in ev.items() if k not in ("other_examples", "tiles", "matrix")}
    if "other_examples" in ev and isinstance(ev["other_examples"], list):
        compact_ev["other_examples_count"] = len(ev["other_examples"])
        compact_ev["other_examples_summary"] = [
            {
                k: oe[k]
                for k in ("a", "b", "rows_a", "rows_b", "n", "kind", "rule", "asset", "asset_a", "delta")
                if isinstance(oe, dict) and k in oe
            }
            for oe in ev["other_examples"][:10]
        ]

    if not attached_images and not extra_text_blocks:
        return "", [], meta_info
    prompt_parts = [
        SYSTEM_INSTRUCTIONS,
        "",
        f"=== PAPER ===",
        f"ID: {pmcid} | Journal: {xml_info['journal'] or hit.get('journal') or ''} | Year: {xml_info['year'] or hit.get('year') or ''}",
        f"Title: {xml_info['title'] or hit.get('title') or ''}",
    ]
    if xml_info["abstract"]:
        prompt_parts.append(f"Abstract: {xml_info['abstract'][:600]}")
    if xml_info["data_availability"]:
        prompt_parts.append(f"Data availability / supplementary notes: {xml_info['data_availability'][:800]}")
    if caption_blocks:
        prompt_parts.append("\n=== FIGURE / SUPPLEMENT CAPTIONS ===\n" + "\n\n".join(c[:1200] for c in caption_blocks))
    if rel_paras:
        prompt_parts.append("\n=== RELEVANT RESULTS / METHODS EXCERPTS ===\n" + rel_paras[:1200])
    prompt_parts.append(
        "\n=== SCANNER HIT ===\n"
        f"Scanner rule: {scanner_name}\n"
        f"Summary: {hit.get('summary') or ''}\n"
        f"Metrics JSON: {json.dumps(compact_ev, default=str)[:2400]}"
    )
    if extra_text_blocks:
        prompt_parts.append("\n=== EXTRACTED ASSET DATA ===\n" + "\n\n".join(extra_text_blocks)[:5500])
    if attached_images:
        names = ", ".join(p.name for p in attached_images)
        prompt_parts.append(
            f"\n=== ATTACHED IMAGES ({names}) ===\n"
            "Cyan box = Region A; Magenta box = Region B. Check the exact panel labels, row/column headers, and caption before deciding."
        )
    return "\n".join(prompt_parts), attached_images, meta_info


def run_codex_prescreen(
    prompt: str,
    images: list[Path],
    *,
    model: str,
    effort: str,
    schema_path: Path,
    timeout_sec: int = 90,
) -> dict[str, Any]:
    EMPTY_WORKDIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        CODEX_BIN,
        "exec",
        "-C",
        str(EMPTY_WORKDIR),
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-s",
        "read-only",
        "--ephemeral",
        "--skip-git-repo-check",
        "--output-schema",
        str(schema_path),
        "--json",
    ]
    for im in images:
        cmd.extend(["-i", str(im)])
    cmd.append("-")

    env = {**os.environ, "CODEX_HOME": str(CODEX_HOME)}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "elapsed_sec": round(time.monotonic() - t0, 2)}

    elapsed = round(time.monotonic() - t0, 2)
    final_text = None
    usage = {}
    err_msg = None
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        et = evt.get("type")
        if et == "item.completed" and isinstance(evt.get("item"), dict) and evt["item"].get("type") == "agent_message":
            final_text = evt["item"].get("text")
        elif et == "turn.completed":
            usage = evt.get("usage") or {}
        elif et in ("error", "turn.failed"):
            err_msg = str(evt)[:300]

    if not final_text:
        return {
            "ok": False,
            "error": err_msg or f"rc={proc.returncode} stderr={(proc.stderr or '')[-250:]}",
            "elapsed_sec": elapsed,
            "usage": usage,
        }
    try:
        parsed = json.loads(final_text)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"bad_json: {exc}", "elapsed_sec": elapsed, "usage": usage}

    return {"ok": True, "result": parsed, "elapsed_sec": elapsed, "usage": usage}


def sample_backtest_hits(tp_img: int, tp_tab: int, fp_img: int, fp_tab: int) -> list[dict[str, Any]]:
    img_rules = (
        "batch_v21/small_patch_cross_panel_clone",
        "batch_v21/partial_edit_and_liquify_tampering",
        "batch_v21/single_band_blot_reuse",
        "batch_v21/blurred_or_noisy_reuse",
        "batch_v21/stain_lut_invariant_reuse",
        "batch_v21/asift_stretched_reuse",
        "batch_v3/sift_overlap",
        "batch_v16/supp_pdf_sift_overlap",
    )
    tab_rules = (
        "batch_v8/offset_clone_splice",
        "batch_v6/partial_column_affine",
        "batch_v6/partial_column_scale",
        "batch_v6/partial_column_shift",
        "batch_v10/any_position_midpoint_and_sd_mean",
        "batch_v10/within_column_shifted_tails",
        "batch_v15/digit_edit_replicate_clone",
        "batch_v19/lagged_piecewise_gain_cycling_noise",
    )
    out: list[dict[str, Any]] = []
    with connect() as conn:
        # True positives: confirmed critical/high findings (plus ALL promoted v21 hits since they are our toughest edge case)
        tp_v21 = conn.execute(
            """
            SELECT h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                   c.s3_key, c.title, c.journal, c.year,
                   'TP' AS ground_truth,
                   COALESCE(f.effective_severity, 'promoted_v21') AS gt_detail
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            LEFT JOIN findings f ON f.source_hit_id = h.id
            WHERE h.scanner_name LIKE 'batch_v21/%%'
              AND h.status = 'promoted'
              AND h.paper_id LIKE 'PMC%%'
              AND COALESCE(f.effective_verdict, 'confirmed') <> 'dismissed'
            ORDER BY h.id DESC
            LIMIT %s
            """,
            (min(12, tp_img),),
        ).fetchall()
        out.extend(dict(r) for r in tp_v21)
        need_more_img = tp_img - len(tp_v21)
        if need_more_img > 0:
            tp_other_img = conn.execute(
                """
                SELECT DISTINCT ON (h.id) h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                       c.s3_key, c.title, c.journal, c.year,
                       'TP' AS ground_truth, f.effective_severity AS gt_detail
                FROM findings f
                JOIN scanner_hits h ON h.id = f.source_hit_id
                LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
                WHERE f.effective_verdict = 'confirmed'
                  AND f.effective_severity IN ('critical', 'high')
                  AND h.scanner_name IN ('batch_v3/sift_overlap', 'batch_v16/supp_pdf_sift_overlap')
                  AND h.paper_id LIKE 'PMC%%'
                ORDER BY h.id DESC
                LIMIT %s
                """,
                (need_more_img,),
            ).fetchall()
            out.extend(dict(r) for r in tp_other_img)

        tp_tab_rows = conn.execute(
            """
            SELECT DISTINCT ON (h.id) h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                   c.s3_key, c.title, c.journal, c.year,
                   'TP' AS ground_truth, f.effective_severity AS gt_detail
            FROM findings f
            JOIN scanner_hits h ON h.id = f.source_hit_id
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            WHERE f.effective_verdict = 'confirmed'
              AND f.effective_severity IN ('critical', 'high')
              AND h.scanner_name = ANY(%s)
              AND h.paper_id LIKE 'PMC%%'
            ORDER BY h.id DESC
            LIMIT %s
            """,
            (list(tab_rules), tp_tab),
        ).fetchall()
        out.extend(dict(r) for r in tp_tab_rows)

        fp_img_rows = conn.execute(
            """
            SELECT h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                   c.s3_key, c.title, c.journal, c.year,
                   'FP' AS ground_truth,
                   COALESCE(h.source_metadata->>'dismiss_reason', 'dismissed') AS gt_detail
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            WHERE h.status = 'dismissed'
              AND h.source_metadata->>'dismissed_by' LIKE 'pool-s1-%%'
              AND h.scanner_name = ANY(%s)
              AND h.paper_id LIKE 'PMC%%'
            ORDER BY (h.source_metadata->>'dismissed_at')::timestamptz DESC
            LIMIT %s
            """,
            (list(img_rules), fp_img),
        ).fetchall()
        out.extend(dict(r) for r in fp_img_rows)

        fp_tab_rows = conn.execute(
            """
            SELECT h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                   c.s3_key, c.title, c.journal, c.year,
                   'FP' AS ground_truth,
                   COALESCE(h.source_metadata->>'dismiss_reason', 'dismissed') AS gt_detail
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            WHERE h.status = 'dismissed'
              AND h.source_metadata->>'dismissed_by' LIKE 'pool-s1-%%'
              AND h.scanner_name = ANY(%s)
              AND h.paper_id LIKE 'PMC%%'
            ORDER BY (h.source_metadata->>'dismissed_at')::timestamptz DESC
            LIMIT %s
            """,
            (list(tab_rules), fp_tab),
        ).fetchall()
        out.extend(dict(r) for r in fp_tab_rows)
    return out


def run_backtest(args: argparse.Namespace) -> None:
    hits = sample_backtest_hits(args.tp_img, args.tp_tab, args.fp_img, args.fp_tab)
    print(
        f"Loaded {len(hits)} ground-truth hits: "
        f"TP={sum(1 for h in hits if h['ground_truth']=='TP')}, "
        f"FP={sum(1 for h in hits if h['ground_truth']=='FP')}",
        flush=True,
    )

    schema_path = Path(tempfile.gettempdir()) / "prescreen_schema.json"
    schema_path.write_text(json.dumps(OUTPUT_SCHEMA), encoding="utf-8")

    # Stage evidence packs once on disk so multiple models see identical inputs.
    pack_root = Path(tempfile.mkdtemp(prefix="prescreen_bt_"))
    packs: dict[int, tuple[str, list[Path], dict[str, Any]]] = {}

    def build_one(hit):
        hd = pack_root / str(hit["id"])
        hd.mkdir(parents=True, exist_ok=True)
        try:
            return hit["id"], build_evidence_pack(hit, hd)
        except Exception as exc:
            return hit["id"], ("", [], {"error": str(exc), "mode": "error"})

    t_pack = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool:
        for hid, res in pool.map(build_one, hits):
            packs[hid] = res
    print(f"Built {len(packs)} evidence packs in {time.monotonic() - t_pack:.1f}s", flush=True)

    summary_out: dict[str, Any] = {"hits": len(hits), "models": {}}
    try:
        for model in args.models:
            print(f"\n=== BACKTESTING MODEL: {model} (effort={args.effort}, workers={args.workers}) ===", flush=True)
            results: list[dict[str, Any]] = []

            def eval_one(hit):
                prompt, imgs, pmeta = packs[hit["id"]]
                if not prompt:
                    return {**hit, "pack_meta": pmeta, "call": {"ok": False, "error": pmeta.get("error", "empty")}}
                call = run_codex_prescreen(prompt, imgs, model=model, effort=args.effort, schema_path=schema_path)
                return {
                    "id": hit["id"],
                    "paper_id": hit["paper_id"],
                    "scanner_name": hit["scanner_name"],
                    "ground_truth": hit["ground_truth"],
                    "gt_detail": hit["gt_detail"],
                    "mode": pmeta.get("mode"),
                    "num_images": pmeta.get("num_images", 0),
                    "fetch_sec": pmeta.get("fetch_sec", 0.0),
                    "call": call,
                }

            t_m = time.monotonic()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(eval_one, h) for h in hits]
                for i, fut in enumerate(as_completed(futs), 1):
                    results.append(fut.result())
                    if i % 15 == 0 or i == len(hits):
                        print(f"  progress {i}/{len(hits)} ({time.monotonic()-t_m:.1f}s)", flush=True)

            ok_res = [r for r in results if r["call"].get("ok")]
            tps = [r for r in ok_res if r["ground_truth"] == "TP"]
            fps = [r for r in ok_res if r["ground_truth"] == "FP"]

            in_toks = [r["call"].get("usage", {}).get("input_tokens", 0) for r in ok_res]
            cached_toks = [r["call"].get("usage", {}).get("cached_input_tokens", 0) for r in ok_res]
            out_toks = [r["call"].get("usage", {}).get("output_tokens", 0) for r in ok_res]
            reas_toks = [r["call"].get("usage", {}).get("reasoning_output_tokens", 0) for r in ok_res]
            elaps = [r["call"].get("elapsed_sec", 0) for r in ok_res]

            print(
                f"  Completed: {len(ok_res)}/{len(results)} ok (TP={len(tps)}, FP={len(fps)}) | "
                f"mean elapsed={sum(elaps)/max(1,len(elaps)):.2f}s | "
                f"mean tokens: in={sum(in_toks)/max(1,len(in_toks)):.0f} "
                f"(cached={sum(cached_toks)/max(1,len(cached_toks)):.0f}, "
                f"uncached={(sum(in_toks)-sum(cached_toks))/max(1,len(in_toks)):.0f}), "
                f"out={sum(out_toks)/max(1,len(out_toks)):.0f} "
                f"(reasoning={sum(reas_toks)/max(1,len(reas_toks)):.0f})",
                flush=True,
            )

            thresh_stats = {}
            for thr in (0.80, 0.85, 0.90, 0.95, 0.98):
                tp_missed = [
                    r for r in tps
                    if r["call"]["result"]["is_false_positive"] and r["call"]["result"]["fp_confidence"] >= thr
                ]
                fp_caught = [
                    r for r in fps
                    if r["call"]["result"]["is_false_positive"] and r["call"]["result"]["fp_confidence"] >= thr
                ]
                img_fp = [r for r in fps if r["mode"] == "image"]
                img_fp_c = [r for r in fp_caught if r["mode"] == "image"]
                tab_fp = [r for r in fps if r["mode"] != "image"]
                tab_fp_c = [r for r in fp_caught if r["mode"] != "image"]
                print(
                    f"  threshold >= {thr:.2f}: "
                    f"TP_missed={len(tp_missed):2d}/{len(tps)} ({100*len(tp_missed)/max(1,len(tps)):4.1f}% FN) | "
                    f"FP_caught={len(fp_caught):2d}/{len(fps)} ({100*len(fp_caught)/max(1,len(fps)):4.1f}% saved) "
                    f"[img={len(img_fp_c)}/{len(img_fp)}, tab={len(tab_fp_c)}/{len(tab_fp)}]",
                    flush=True,
                )
                thresh_stats[str(thr)] = {
                    "tp_missed": len(tp_missed),
                    "tp_total": len(tps),
                    "fp_caught": len(fp_caught),
                    "fp_total": len(fps),
                }

            missed_90 = [
                r for r in tps
                if r["call"]["result"]["is_false_positive"] and r["call"]["result"]["fp_confidence"] >= 0.90
            ]
            if missed_90:
                print("  !!! MISSED TRUE POSITIVES AT >=0.90:", flush=True)
                for r in missed_90:
                    res = r["call"]["result"]
                    print(f"    #{r['id']} {r['paper_id']} [{r['scanner_name']}] ({r['gt_detail']}) conf={res['fp_confidence']} cat={res['category']}: {res['reason'][:160]}", flush=True)

            summary_out["models"][model] = {
                "ok": len(ok_res),
                "total": len(results),
                "thresholds": thresh_stats,
                "results": results,
            }

        if args.out_json:
            Path(args.out_json).write_text(json.dumps(summary_out, indent=2, default=str), encoding="utf-8")
            print(f"\nWrote detailed backtest JSON to {args.out_json}", flush=True)
    finally:
        shutil.rmtree(pack_root, ignore_errors=True)


def run_gate(args: argparse.Namespace) -> None:
    then_spec = json.loads(Path(args.then_cmd_file).read_text(encoding="utf-8"))
    then_cmd: list[str] = then_spec["cmd"]
    then_env: dict[str, str] = then_spec.get("env") or os.environ.copy()

    def exec_full_agent(reason: str) -> None:
        print(json.dumps({"prescreen": "pass_to_full_agent", "hit_id": args.hit_id, "reason": reason}), flush=True)
        os.execvpe(then_cmd[0], then_cmd, then_env)

    try:
        with connect() as conn:
            row = conn.execute(
                """
                SELECT h.id, h.paper_id, h.scanner_name, h.summary, h.evidence_json,
                       c.s3_key, c.title, c.journal, c.year
                FROM scanner_hits h
                LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
                WHERE h.id = %s
                """,
                (args.hit_id,),
            ).fetchone()
        if not row:
            exec_full_agent("hit_not_found")
            return
        hit = dict(row)
        if not str(hit["paper_id"]).startswith("PMC"):
            exec_full_agent("non_pmc_paper")
            return
    except Exception as exc:
        exec_full_agent(f"db_error:{type(exc).__name__}")
        return

    schema_path = Path(tempfile.gettempdir()) / "prescreen_schema.json"
    if not schema_path.is_file():
        schema_path.write_text(json.dumps(OUTPUT_SCHEMA), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix=f"ps_gate_{args.hit_id}_") as td:
        try:
            prompt, imgs, pmeta = build_evidence_pack(hit, Path(td))
        except Exception as exc:
            exec_full_agent(f"pack_error:{type(exc).__name__}")
            return
        if not prompt:
            exec_full_agent("empty_pack")
            return
        call = run_codex_prescreen(
            prompt,
            imgs,
            model=args.model,
            effort=args.effort,
            schema_path=schema_path,
            timeout_sec=args.timeout_sec,
        )

    event = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hit_id": args.hit_id,
        "paper_id": hit["paper_id"],
        "scanner_name": hit["scanner_name"],
        "worker": args.worker,
        "model": args.model,
        "effort": args.effort,
        "threshold": args.threshold,
        "ok": call.get("ok", False),
        "elapsed_sec": call.get("elapsed_sec"),
        "usage": call.get("usage") or {},
        "result": call.get("result"),
        "error": call.get("error"),
    }
    try:
        ev_log = Path("/home/marcus/projects/science-audit/data_tmp/worker_pool/prescreen_events.jsonl")
        ev_log.parent.mkdir(parents=True, exist_ok=True)
        with ev_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
    except OSError:
        pass

    if not call.get("ok"):
        exec_full_agent(f"call_error:{call.get('error')}")
        return

    res = call["result"]
    conf = float(res.get("fp_confidence") or 0.0)
    is_fp = bool(res.get("is_false_positive"))
    cat = str(res.get("category") or "benign")
    note_txt = str(res.get("reason") or "").strip()[:320]

    if is_fp and conf >= args.threshold and cat != "suspicious_or_uncertain":
        reason_code = f"prescreen_{cat}"[:60]
        full_note = f"[prescreen {args.model} low conf={conf:.2f}] {note_txt}"
        queue_cli = str(ROOT / "scripts" / "audit_queue_cli.py")
        py_bin = sys.executable
        proc = subprocess.run(
            [
                py_bin,
                queue_cli,
                "dismiss-s1",
                "--worker",
                args.worker,
                "--hit-id",
                str(args.hit_id),
                "--reason-code",
                reason_code,
                "--note",
                full_note,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            print(
                json.dumps(
                    {
                        "hit_id": args.hit_id,
                        "action": "dismissed",
                        "prescreened_by": args.model,
                        "fp_confidence": conf,
                        "category": cat,
                        "note": full_note,
                    }
                ),
                flush=True,
            )
            return
        exec_full_agent(f"dismiss_failed_rc_{proc.returncode}")
        return

    exec_full_agent(f"below_threshold_is_fp={is_fp}_conf={conf:.2f}_cat={cat}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("backtest")
    bt.add_argument("--models", nargs="+", default=["gpt-6.2-sol", "gpt-6.1-terra"])
    bt.add_argument("--effort", default="low")
    bt.add_argument("--workers", type=int, default=10)
    bt.add_argument("--tp-img", type=int, default=22)
    bt.add_argument("--tp-tab", type=int, default=18)
    bt.add_argument("--fp-img", type=int, default=35)
    bt.add_argument("--fp-tab", type=int, default=25)
    bt.add_argument("--out-json", default="/tmp/prescreen_backtest.json")

    gt = sub.add_parser("gate")
    gt.add_argument("--hit-id", type=int, required=True)
    gt.add_argument("--worker", required=True)
    gt.add_argument("--model", default="gpt-6.1-terra")
    gt.add_argument("--effort", default="low")
    gt.add_argument("--threshold", type=float, default=0.90)
    gt.add_argument("--timeout-sec", type=int, default=75)
    gt.add_argument("--then-cmd-file", required=True)

    args = ap.parse_args()
    if args.cmd == "backtest":
        run_backtest(args)
    elif args.cmd == "gate":
        run_gate(args)


if __name__ == "__main__":
    main()
