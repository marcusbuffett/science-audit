"""Track F (v14): Non-duplication visual forensics for microscopy & raw blots.

Three orthogonal, zero-duplication visual forensic detectors:

1. ``microscopy_ai_or_provenance_metadata``:
   Inspects raw binary metadata of figure files (TIFF/PNG/JPEG) and raster
   ``/XObject`` streams inside PDFs for:
   - Explicit AI generation / Generative Fill provenance (C2PA
     ``trainedAlgorithmicMedia``, Adobe Firefly, Photoshop Generative Fill,
     ComfyUI, AUTOMATIC1111, Stable Diffusion, Midjourney, DALL-E, FLUX),
     excluding papers whose topic is generative AI / synthetic imaging.
   - Microscopy acquisition contradictions across OME-XML / ImageJ / TIFF /
     EXIF tags: >2x exposure/gain discrepancy on compared conditions in the
     same channel, contradictory/reused non-generic original source filenames,
     or impossible acquisition timestamps on claimed live time-courses.

2. ``inpainting_noise_deadzone``:
   Detects selective erasure / airbrushing / rectangular cover-up patches
   inside noisy continuous-tone Western blot strips and micrographs where
   local variance drops to near-zero against noisy surrounding gel grain
   while matching mid-gray background intensity (avoiding white/black
   saturation, scale bars, text labels, vector charts, and JPEG 8x8 blocks).

3. ``raw_blot_vs_main_mismatch``:
   Compares published main-figure Western blot strips against supplemental
   uncropped raw-blot PDFs/images via multi-scale NCC across normal,
   horizontal-flip, vertical-flip, 180-degree rotation, and inverted polarity.
   Flags orientation contradictions (``NCC >= 0.88`` only after flip/rotation
   while un-transformed best match across the raw supplement is ``< 0.55``)
   and unsignaled non-adjacent lane splices without a visible divider line.
"""

from __future__ import annotations

import io
import json
import math
import re
import struct
import zlib
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import cv2 as cv
try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np
from defusedxml import ElementTree as ET
from PIL import Image

from ._pdf_safe import disable_struct_tree, shrink_store

MODULE = "raw_visual_v14"
V14_RULES = {
    "microscopy_ai_or_provenance_metadata",
    "inpainting_noise_deadzone",
    "raw_blot_vs_main_mismatch",
}
V14_RAW_VISUAL_RULES = V14_RULES

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
LOSSLESS_EXTS = {".tif", ".tiff", ".png"}
XML_EXTS = {".xml", ".nxml"}

# ---------------------------------------------------------------------------
# Rule 1: AI provenance & microscopy metadata constants
# ---------------------------------------------------------------------------

# Papers *about* generative AI / synthetic imaging are excluded from AI-metadata hits.
AI_TOPIC_EXCLUSION_RX = re.compile(
    r"\b(?:"
    r"stable\s+diffusion|"
    r"diffusion\s+model(?:s)?|"
    r"latent\s+diffusion|"
    r"text[-\s]to[-\s]image|"
    r"image\s+generation|"
    r"image\s+synthesis|"
    r"synthetic\s+image(?:s|ry)?|"
    r"generative\s+ai|"
    r"generative\s+artificial\s+intelligence|"
    r"generative\s+adversarial|"
    r"generative\s+fill|"
    r"midjourney|"
    r"dall[\-\u00b7\u2022]?e(?:\s*[23])?|"
    r"adobe\s+firefly|"
    r"comfyui|"
    r"automatic1111|"
    r"deepfake(?:s)?|"
    r"ai[-\s]generated\s+(?:image|figure|microscop|histolog|radiolog|art)|"
    r"image\s+inpainting|"
    r"c2pa|"
    r"content\s+credentials|"
    r"flux\.1"
    r")\b",
    re.IGNORECASE,
)

# High-precision AI generation / Generative Fill metadata signatures.
AI_METADATA_SIGNATURES: list[tuple[str, re.Pattern[str], float]] = [
    (
        "c2pa_trained_algorithmic_media",
        re.compile(
            r"(?:trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia)",
            re.IGNORECASE,
        ),
        0.99,
    ),
    (
        "adobe_firefly_or_genfill",
        re.compile(
            r"\b(?:Adobe\s+Firefly|Firefly\s+Image|Generative\s+Fill|Generative\s+Expand)\b"
            r"|adobe:firefly",
            re.IGNORECASE,
        ),
        0.98,
    ),
    (
        "comfyui_workflow",
        re.compile(
            r"\bComfyUI\b|\"class_type\"\s*:\s*\"(?:KSampler|CheckpointLoaderSimple|CLIPTextEncode)\"",
            re.IGNORECASE,
        ),
        0.99,
    ),
    (
        "automatic1111_sd_params",
        re.compile(
            r"\bAUTOMATIC1111\b|(?:Negative\s+prompt:\s*.{0,500}Steps:\s*\d+,\s*Sampler:)",
            re.IGNORECASE | re.DOTALL,
        ),
        0.99,
    ),
    (
        "stable_diffusion",
        re.compile(r"\bStable\s+Diffusion\b", re.IGNORECASE),
        0.97,
    ),
    (
        "midjourney",
        re.compile(r"\bMidjourney\b", re.IGNORECASE),
        0.98,
    ),
    (
        "dalle_openai",
        re.compile(
            r"\bDALL[\-\u00b7\u2022]E(?:\s*[23])?\b|"
            r"\bgpt-image-1\b|"
            r"(?:c2pa.{0,400}(?:OpenAI|ChatGPT|DALL))",
            re.IGNORECASE | re.DOTALL,
        ),
        0.98,
    ),
    (
        "flux_black_forest_labs",
        re.compile(
            r"\b(?:Black\s+Forest\s+Labs|FLUX\.1(?:\s*[\-\[]?(?:dev|schnell|pro|fill))?)\b",
            re.IGNORECASE,
        ),
        0.97,
    ),
    (
        "other_ai_generators",
        re.compile(
            r"\b(?:InvokeAI|NovelAI|Ideogram\s+AI|Leonardo\.Ai|Recraft\s+V[23])\b",
            re.IGNORECASE,
        ),
        0.96,
    ),
]

# Conditions for microscopy comparison & contradiction checks.
CONTROL_CONDITION_RX = re.compile(
    r"(?:^|[_\-\s/(])(control|ctrl|mock|vehicle|veh|dmso|pbs|untreated|wt|wild[\-\s]?type|normal|sham|scr|scramble|si[\-\s]?nc|sh[\-\s]?nc|empty[\-\s]?vector)(?:$|[_\-\s/)0-9])",
    re.IGNORECASE,
)
TREATED_CONDITION_RX = re.compile(
    r"(?:^|[_\-\s/(])(treat(?:ed|ment)?|drug|inhibitor|ko|knockout|knockdown|kd|mutant|mut|oe|overexpress(?:ion|ed)?|si[\-\s]?[a-z0-9]{2,}|sh[\-\s]?[a-z0-9]{2,}|patient|tumor|cancer|model|injured|stimulated|induced)(?:$|[_\-\s/)0-9])",
    re.IGNORECASE,
)

# Multi-exposure / calibration exclusion in captions.
MULTI_EXPOSURE_CAPTION_RX = re.compile(
    r"\b(?:long(?:er)?\s+exposure|short(?:er)?\s+exposure|high(?:er)?\s+exposure|"
    r"low(?:er)?\s+exposure|exposure\s+(?:series|time\s+optimization|calibration)|"
    r"overexpos(?:ed|ure)|hdr|high\s+dynamic\s+range|saturation\s+test)\b",
    re.IGNORECASE,
)

# Live-cell / in vivo time-course indicators vs fixed-sample indicators.
LIVE_IMAGING_RX = re.compile(
    r"\b(?:live[-\s]?cell|time[-\s]?lapse|in\s+vivo\s+imaging|intravital|"
    r"longitudinal\s+imaging|serial\s+imaging|bioluminescence\s+imaging|ivis)\b",
    re.IGNORECASE,
)
FIXED_SAMPLE_RX = re.compile(
    r"\b(?:paraformaldehyde|pfa|formalin|paraffin|cryosection|fixed|fixation|"
    r"harvested|sacrificed|euthanized|embedded|h&e|immunohistochemistry|ihc)\b",
    re.IGNORECASE,
)

TIMEPOINT_RX = re.compile(
    r"(?:^|[_\-\s/(])(?:day|d)[\s_\-]?(\d{1,3})\b|"
    r"(?:^|[_\-\s/(])(\d{1,3})\s*(?:days?|d)\b|"
    r"(?:^|[_\-\s/(])(\d{1,3})\s*(?:hours?|hrs?|h)\b|"
    r"(?:^|[_\-\s/(])(?:week|wk|w)[\s_\-]?(\d{1,2})\b",
    re.IGNORECASE,
)

CHANNEL_RX = re.compile(
    r"\b(dapi|hoechst|gfp|egfp|fitc|alexa\s*488|cy2|rfp|mcherry|tritc|alexa\s*555|"
    r"alexa\s*568|alexa\s*594|cy3|cy5|alexa\s*647|brightfield|bf|phase|dic|merge|merged)\b",
    re.IGNORECASE,
)

GENERIC_FILENAME_RX = re.compile(
    r"^(?:image|img|fig(?:ure)?|panel|picture|untitled|temp|tmp|scan|slide|photo|"
    r"capture|snapshot|export|composite|merge|merged|result|output|file|document|"
    r"s\d+|fig\d+[a-z]?|\d+|a|b|c|d|e|f)(?:\.[a-z0-9]{1,5})?$",
    re.IGNORECASE,
)

# Raw blot supplement filename & XML caption classifiers.
RAW_BLOT_NAME_RX = re.compile(
    r"(?:raw[_\-\s]?image|uncropped|original[_\-\s]?(?:blot|gel|membrane|image|data|western)|"
    r"full[_\-\s]?(?:blot|gel|membrane|length)|s\d+[_\-\s]?raw|blot|gel|western)",
    re.IGNORECASE,
)
SUPP_FILE_NAME_RX = re.compile(
    r"(?:moesm\d+|\.s\d{3,4}\b|supp(?:lement(?:ary|al)?)?|[-_]data\d*|source[_\-\s]?data)",
    re.IGNORECASE,
)
NON_BLOT_SUPP_RX = re.compile(
    r"(?:peer\s+review|reporting\s+summary|checklist|editorial|description\s+of\s+additional|"
    r"supplementary\s+table|table\s+s\d+|arr[ai]ve|consort|prisma|strobe|mdar)",
    re.IGNORECASE,
)
MAIN_NON_FIG_RX = re.compile(
    r"(?:\.t\d{3,4}\b|_tab\d+_|\.e\d{3,4}\b|scheme|graphical_abstract|toc)",
    re.IGNORECASE,
)
BLOT_TEXT_RX = re.compile(
    r"\b(?:western\s+blot|immunoblot|uncropped|raw\s+image|original\s+(?:blot|gel|membrane)|"
    r"full[-\s]length\s+(?:blot|gel|membrane)|kda|gapdh|actin|tubulin|vinculin|lamin|"
    r"sds[-\s]?page|pvdf|nitrocellulose|chemiluminescen)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# XML / caption parsing helpers
# ---------------------------------------------------------------------------


def _load_xml_context(
    files: list[Path], xml: str | Path | None
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Return (article_text_summary, fig_captions_by_href, supp_captions_by_href)."""
    xml_text = ""
    if isinstance(xml, Path):
        if xml.is_file():
            xml_text = xml.read_text(errors="ignore")
    elif isinstance(xml, str):
        p = Path(xml)
        if len(xml) < 512 and "\n" not in xml and p.is_file():
            xml_text = p.read_text(errors="ignore")
        else:
            xml_text = xml
    else:
        for f in files:
            if f.suffix.lower() in XML_EXTS and f.is_file():
                try:
                    xml_text = f.read_text(errors="ignore")
                    break
                except OSError:
                    continue

    if not xml_text:
        return "", {}, {}

    fig_caps: dict[str, str] = {}
    supp_caps: dict[str, str] = {}
    title_abstract_parts: list[str] = []

    try:
        root = ET.fromstring(xml_text.encode("utf-8", errors="ignore"))
        for tag in ("article-title", "abstract", "kwd-group"):
            for elem in root.iter():
                local = elem.tag.split("}")[-1]
                if local == tag:
                    txt = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
                    if txt:
                        title_abstract_parts.append(txt)

        for elem in root.iter():
            local = elem.tag.split("}")[-1]
            if local == "fig":
                cap = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
                for g in elem.iter():
                    if g.tag.split("}")[-1] == "graphic":
                        for k, v in g.attrib.items():
                            if k.endswith("href") and v:
                                fig_caps[Path(v).name.lower()] = cap
                                fig_caps[Path(v).stem.lower()] = cap
            elif local == "supplementary-material":
                cap = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
                for m in elem.iter():
                    if m.tag.split("}")[-1] in ("media", "graphic", "supplementary-material"):
                        for k, v in m.attrib.items():
                            if k.endswith("href") and v:
                                supp_caps[Path(v).name.lower()] = cap
                                supp_caps[Path(v).stem.lower()] = cap
    except Exception:
        # Fallback regex extraction for malformed XML snippets
        for m in re.finditer(r"<article-title[^>]*>(.*?)</article-title>", xml_text, re.S | re.I):
            title_abstract_parts.append(re.sub(r"<[^>]+>", " ", m.group(1)))
        for m in re.finditer(r"<abstract[^>]*>(.*?)</abstract>", xml_text, re.S | re.I):
            title_abstract_parts.append(re.sub(r"<[^>]+>", " ", m.group(1)))

    summary = re.sub(r"\s+", " ", " ".join(title_abstract_parts)).strip()
    return summary, fig_caps, supp_caps


def _lookup_caption(path: Path, captions: dict[str, str]) -> str:
    if not captions:
        return ""
    name = path.name.lower()
    stem = path.stem.lower()
    if name in captions:
        return captions[name]
    if stem in captions:
        return captions[stem]
    # Handle fetch.py prefixed names like "3-pone.0251035.g001.jpg"
    stripped = re.sub(r"^\d+-", "", name)
    stripped_stem = re.sub(r"^\d+-", "", stem)
    if stripped in captions:
        return captions[stripped]
    if stripped_stem in captions:
        return captions[stripped_stem]
    for k, v in captions.items():
        if k and (k in name or stem.endswith(k)):
            return v
    return ""


# ---------------------------------------------------------------------------
# Rule 1: Binary metadata extraction (PNG, JPEG, TIFF, PDF)
# ---------------------------------------------------------------------------


def _extract_png_chunks(raw: bytes) -> dict[str, str]:
    """Parse PNG tEXt, iTXt, zTXt, and caBX/eXIf metadata chunks."""
    out: dict[str, str] = {}
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return out
    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > n:
            break
        data = raw[data_start:data_end]
        pos = data_end + 4

        if ctype == b"IEND":
            break
        if ctype == b"tEXt":
            sep = data.find(b"\x00")
            if sep > 0:
                key = data[:sep].decode("latin1", errors="ignore")
                val = data[sep + 1 :].decode("utf-8", errors="replace")
                out[f"png:tEXt:{key}"] = val[:20000]
        elif ctype == b"zTXt":
            sep = data.find(b"\x00")
            if sep > 0 and sep + 2 <= len(data):
                key = data[:sep].decode("latin1", errors="ignore")
                try:
                    val = zlib.decompress(data[sep + 2 :]).decode("utf-8", errors="replace")
                    out[f"png:zTXt:{key}"] = val[:20000]
                except zlib.error:
                    pass
        elif ctype == b"iTXt":
            sep = data.find(b"\x00")
            if sep > 0 and sep + 3 <= len(data):
                key = data[:sep].decode("latin1", errors="ignore")
                comp_flag = data[sep + 1]
                rest = data[sep + 3 :]
                # skip language tag and translated keyword
                s1 = rest.find(b"\x00")
                if s1 >= 0:
                    rest = rest[s1 + 1 :]
                    s2 = rest.find(b"\x00")
                    if s2 >= 0:
                        payload = rest[s2 + 1 :]
                        if comp_flag == 1:
                            try:
                                payload = zlib.decompress(payload)
                            except zlib.error:
                                payload = b""
                        out[f"png:iTXt:{key}"] = payload.decode("utf-8", errors="replace")[:30000]
        elif ctype == b"caBX":
            # C2PA JUMBF box in PNG
            text = _extract_printable_ascii(data, max_len=30000)
            if text:
                out["png:caBX:c2pa"] = text
        elif ctype == b"eXIf":
            text = _extract_printable_ascii(data, max_len=15000)
            if text:
                out["png:eXIf"] = text
    return out


def _extract_jpeg_segments(raw: bytes) -> dict[str, str]:
    """Parse JPEG APP1 (EXIF/XMP), APP11 (C2PA JUMBF), APP13 (Photoshop), COM."""
    out: dict[str, str] = {}
    if not raw.startswith(b"\xff\xd8"):
        return out
    pos = 2
    n = len(raw)
    idx = 0
    while pos + 4 <= n:
        if raw[pos] != 0xFF:
            break
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS (start of compressed scan)
            break
        if marker in (0x01,) or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        data = raw[pos + 2 : pos + seg_len]
        pos += seg_len
        idx += 1

        if marker == 0xE1:  # APP1
            if data.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                out[f"jpeg:APP1:XMP:{idx}"] = data[29:].decode("utf-8", errors="replace")[:40000]
            elif data.startswith(b"http://ns.adobe.com/xmp/extension/\x00"):
                out[f"jpeg:APP1:XMPExt:{idx}"] = data[35:].decode("utf-8", errors="replace")[:40000]
            elif data.startswith(b"Exif\x00\x00"):
                txt = _extract_printable_ascii(data[6:], max_len=20000)
                if txt:
                    out[f"jpeg:APP1:Exif:{idx}"] = txt
        elif marker == 0xEB:  # APP11 (JUMBF / C2PA)
            txt = _extract_printable_ascii(data, max_len=30000)
            if txt:
                out[f"jpeg:APP11:JUMBF:{idx}"] = txt
        elif marker == 0xED:  # APP13 (Photoshop IRB)
            txt = _extract_printable_ascii(data, max_len=20000)
            if txt:
                out[f"jpeg:APP13:IRB:{idx}"] = txt
        elif marker == 0xFE:  # COM
            out[f"jpeg:COM:{idx}"] = data.decode("utf-8", errors="replace")[:10000]
    return out


def _extract_printable_ascii(data: bytes, *, max_len: int = 20000) -> str:
    """Extract contiguous printable ASCII runs (>= 4 chars) from binary metadata."""
    runs = re.findall(rb"[\x20-\x7e]{4,}", data)
    if not runs:
        return ""
    joined = " ".join(r.decode("ascii", errors="ignore") for r in runs)
    return joined[:max_len]


def _rational_to_float(val: Any) -> float | None:
    try:
        if isinstance(val, (int, float)):
            f = float(val)
            return f if math.isfinite(f) else None
        if isinstance(val, tuple) and len(val) == 2 and val[1]:
            return float(val[0]) / float(val[1])
        if hasattr(val, "numerator") and hasattr(val, "denominator") and val.denominator:
            return float(val.numerator) / float(val.denominator)
        if isinstance(val, str):
            s = val.strip()
            if "/" in s:
                a, b = s.split("/", 1)
                bf = float(b)
                return float(a) / bf if bf != 0 else None
            return float(s)
    except Exception:
        return None
    return None


def _parse_timestamp(raw_ts: str | None) -> datetime | None:
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    s = raw_ts.strip().replace("\x00", "")
    # Reject all-zero placeholder EXIF dates
    if not s or s.startswith("0000"):
        return None
    # Strip trailing timezone for uniform naive comparison (keep UTC offset if ISO)
    s_clean = re.sub(r"\.\d+", "", s)
    s_clean = re.sub(r"(?:Z|[+-]\d{2}:?\d{2})$", "", s_clean).strip()
    for fmt in (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y:%m:%d %H:%M",
        "%Y-%m-%d %H:%M",
    ):
        try:
            dt = datetime.strptime(s_clean, fmt)
            if 1995 <= dt.year <= 2035:
                return dt
        except ValueError:
            continue
    return None


def _extract_image_metadata(raw: bytes, ext: str) -> dict[str, Any]:
    """Extract metadata text chunks and structured microscopy tags from raw image bytes."""
    chunks: dict[str, str] = {}
    if ext == ".png" or raw.startswith(b"\x89PNG\r\n\x1a\n"):
        chunks.update(_extract_png_chunks(raw))
    elif ext in (".jpg", ".jpeg") or raw.startswith(b"\xff\xd8"):
        chunks.update(_extract_jpeg_segments(raw))

    microscopy: dict[str, Any] = {
        "exposure_ms": None,
        "gain": None,
        "laser_power": None,
        "physical_size_x": None,
        "acquisition_date": None,
        "channel": None,
        "original_filename": None,
        "software": None,
        "is_microscopy_tagged": False,
        "ome_images": [],
    }

    try:
        with Image.open(io.BytesIO(raw)) as img:
            # PIL info dict (XML/XMP/parameters/ImageJ)
            for k, v in (img.info or {}).items():
                if isinstance(v, bytes):
                    txt = v.decode("utf-8", errors="replace") if len(v) < 60000 else ""
                elif isinstance(v, str):
                    txt = v[:40000]
                else:
                    continue
                if txt and k.lower() not in ("icc_profile", "photoshop"):
                    chunks.setdefault(f"pil:info:{k}", txt)

            # EXIF tags
            exif = img.getexif()
            if exif:
                if 269 in exif and isinstance(exif[269], str):
                    microscopy["original_filename"] = exif[269].strip()
                    chunks["exif:DocumentName"] = exif[269][:2000]
                if 270 in exif and isinstance(exif[270], str):
                    chunks["exif:ImageDescription"] = exif[270][:40000]
                if 305 in exif and isinstance(exif[305], str):
                    microscopy["software"] = exif[305].strip()
                    chunks["exif:Software"] = exif[305][:1000]
                # Sub-IFD Exif (0x8769)
                try:
                    sub = exif.get_ifd(0x8769)
                except Exception:
                    sub = {}
                if sub:
                    if 33434 in sub:  # ExposureTime (seconds)
                        exp_s = _rational_to_float(sub[33434])
                        if exp_s is not None and exp_s > 0:
                            microscopy["exposure_ms"] = exp_s * 1000.0
                    if 34855 in sub:  # ISOSpeedRatings / Gain proxy
                        iso = _rational_to_float(sub[34855])
                        if iso is not None and iso > 0:
                            microscopy["gain"] = iso
                    if 36867 in sub and isinstance(sub[36867], str):  # DateTimeOriginal
                        dt = _parse_timestamp(sub[36867])
                        if dt is not None:
                            microscopy["acquisition_date"] = dt
                            chunks["exif:DateTimeOriginal"] = sub[36867]
                    if 37510 in sub:  # UserComment
                        uc = sub[37510]
                        if isinstance(uc, bytes):
                            uc = uc.decode("utf-8", errors="ignore")
                        if isinstance(uc, str):
                            chunks["exif:UserComment"] = uc[:10000]

            # TIFF-specific tags (ImageDescription=270, XMP=700, ImageJ=50839)
            tag_v2 = getattr(img, "tag_v2", None)
            if tag_v2:
                for tid, tname in (
                    (269, "DocumentName"),
                    (270, "ImageDescription"),
                    (305, "Software"),
                    (315, "Artist"),
                    (700, "XMP"),
                    (33432, "Copyright"),
                    (50839, "IJMetadata"),
                ):
                    if tid in tag_v2:
                        val = tag_v2[tid]
                        if isinstance(val, bytes):
                            txt = _extract_printable_ascii(val, max_len=40000) if tid == 50839 else val.decode("utf-8", errors="replace")[:40000]
                        else:
                            txt = str(val)[:40000]
                        if txt:
                            chunks[f"tiff:{tname}"] = txt
                            if tid == 269 and not microscopy["original_filename"]:
                                microscopy["original_filename"] = txt.strip()
                            if tid == 305 and not microscopy["software"]:
                                microscopy["software"] = txt.strip()
    except Exception:
        pass

    # Parse OME-XML / ImageJ / microscopy key-value metadata inside extracted chunks
    _parse_microscopy_fields_from_chunks(chunks, microscopy)
    return {"chunks": chunks, "microscopy": microscopy}


def _parse_microscopy_fields_from_chunks(
    chunks: dict[str, str], microscopy: dict[str, Any]
) -> None:
    """Extract OME-XML and ImageJ/Bio-Formats acquisition tags from metadata chunks."""
    for key, val in chunks.items():
        if not val:
            continue
        # 1. OME-XML parsing
        if "<OME" in val or "openmicroscopy.org/Schemas/OME" in val:
            microscopy["is_microscopy_tagged"] = True
            ome_start = val.find("<OME")
            if ome_start < 0:
                ome_start = val.find("<?xml")
            snippet = val[ome_start:] if ome_start >= 0 else val
            # Trim trailing garbage after </OME>
            ome_end = snippet.rfind("</OME>")
            if ome_end >= 0:
                snippet = snippet[: ome_end + 6]
            try:
                root = ET.fromstring(snippet.encode("utf-8", errors="ignore"))
                for img_el in root.iter():
                    if img_el.tag.split("}")[-1] != "Image":
                        continue
                    img_info: dict[str, Any] = {
                        "name": img_el.attrib.get("Name", ""),
                        "acquisition_date": None,
                        "physical_size_x": None,
                        "channels": [],
                    }
                    for child in img_el.iter():
                        clocal = child.tag.split("}")[-1]
                        if clocal == "AcquisitionDate" and child.text:
                            dt = _parse_timestamp(child.text)
                            if dt:
                                img_info["acquisition_date"] = dt
                                if microscopy["acquisition_date"] is None:
                                    microscopy["acquisition_date"] = dt
                        elif clocal == "Pixels":
                            psx = _rational_to_float(child.attrib.get("PhysicalSizeX"))
                            if psx:
                                img_info["physical_size_x"] = psx
                                if microscopy["physical_size_x"] is None:
                                    microscopy["physical_size_x"] = psx
                        elif clocal == "Channel":
                            ch_name = child.attrib.get("Name") or child.attrib.get("Fluor") or ""
                            img_info["channels"].append(ch_name)
                        elif clocal == "Plane":
                            exp = _rational_to_float(child.attrib.get("ExposureTime"))
                            if exp is not None and exp > 0:
                                unit = (child.attrib.get("ExposureTimeUnit") or "s").lower()
                                exp_ms = exp * 1000.0 if unit == "s" else exp
                                img_info["exposure_ms"] = exp_ms
                                if microscopy["exposure_ms"] is None:
                                    microscopy["exposure_ms"] = exp_ms
                        elif clocal == "DetectorSettings":
                            g = _rational_to_float(child.attrib.get("Gain"))
                            if g is not None and g > 0:
                                img_info["gain"] = g
                                if microscopy["gain"] is None:
                                    microscopy["gain"] = g
                        elif clocal == "LightSourceSettings":
                            lp = _rational_to_float(child.attrib.get("Attenuation"))
                            if lp is not None and lp > 0:
                                img_info["laser_power"] = lp
                                if microscopy["laser_power"] is None:
                                    microscopy["laser_power"] = lp
                    microscopy["ome_images"].append(img_info)
            except Exception:
                pass

        # 2. ImageJ / Fiji / Leica / Zeiss / Nikon / Olympus Info key-value tags
        if (
            "ImageJ=" in val
            or "PhysicalSizeX" in val
            or re.search(r"\b(?:Exposure\s*Time|Laser\s*Power|Detector\s*Gain|PMT\s*Gain)\s*[:=]", val, re.I)
            or "IJMetadata" in key
        ):
            microscopy["is_microscopy_tagged"] = True
            # Exposure
            m = re.search(
                r"\b(?:Exposure(?:\s*Time)?|ExpTime)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|us|µs)?\b",
                val,
                re.I,
            )
            if m and microscopy["exposure_ms"] is None:
                v = float(m.group(1))
                u = (m.group(2) or "ms").lower()
                if v > 0:
                    if u == "s":
                        v *= 1000.0
                    elif u in ("us", "µs"):
                        v /= 1000.0
                    microscopy["exposure_ms"] = v
            # Gain
            m = re.search(
                r"\b(?:(?:Detector|PMT|Camera|Analog)?\s*Gain)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\b",
                val,
                re.I,
            )
            if m and microscopy["gain"] is None:
                v = float(m.group(1))
                if v > 0:
                    microscopy["gain"] = v
            # Laser Power
            m = re.search(
                r"\b(?:Laser\s*Power|Excitation\s*Power)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*%?",
                val,
                re.I,
            )
            if m and microscopy["laser_power"] is None:
                v = float(m.group(1))
                if v > 0:
                    microscopy["laser_power"] = v
            # PhysicalSizeX
            m = re.search(r"\bPhysicalSizeX\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", val, re.I)
            if m and microscopy["physical_size_x"] is None:
                microscopy["physical_size_x"] = float(m.group(1))
            # Original filename / ImageJ label
            m = re.search(
                r"\b(?:Original\s*File(?:name)?|FileName|Source\s*File|Label)\s*[:=]\s*([^\r\n;]{3,140})",
                val,
                re.I,
            )
            if m and not microscopy["original_filename"]:
                cand = m.group(1).strip().strip("\"'")
                if cand:
                    microscopy["original_filename"] = Path(cand.replace("\\", "/")).name
            # Acquisition date/timestamp
            m = re.search(
                r"\b(?:Acquisition\s*Date|Acquisition\s*Time|DateTimeOriginal|Capture\s*Date)\s*[:=]\s*([0-9]{4}[-:/][0-9]{2}[-:/][0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2})?)",
                val,
                re.I,
            )
            if m and microscopy["acquisition_date"] is None:
                dt = _parse_timestamp(m.group(1))
                if dt:
                    microscopy["acquisition_date"] = dt
            # Channel
            m = re.search(r"\b(?:Channel(?:\s*Name)?|Fluor(?:ophore)?)\s*[:=]\s*([^\r\n;]{2,40})", val, re.I)
            if m and not microscopy["channel"]:
                microscopy["channel"] = m.group(1).strip()


def _extract_pdf_metadata_and_xobjects(
    pdf_path: Path, *, max_xobjects: int = 50
) -> list[tuple[str, dict[str, Any]]]:
    """Extract PDF-level metadata and embedded raster XObject metadata."""
    results: list[tuple[str, dict[str, Any]]] = []
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        disable_struct_tree(doc)
        pdf_chunks: dict[str, str] = {}
        for k, v in (doc.metadata or {}).items():
            if v and isinstance(v, str):
                pdf_chunks[f"pdf:meta:{k}"] = v[:5000]
        try:
            xmp = doc.get_xml_metadata()
            if xmp:
                pdf_chunks["pdf:xmp"] = xmp[:50000]
        except Exception:
            pass
        if pdf_chunks:
            micro: dict[str, Any] = {
                "exposure_ms": None,
                "gain": None,
                "laser_power": None,
                "physical_size_x": None,
                "acquisition_date": None,
                "channel": None,
                "original_filename": None,
                "software": (doc.metadata or {}).get("creator") or (doc.metadata or {}).get("producer"),
                "is_microscopy_tagged": False,
                "ome_images": [],
            }
            _parse_microscopy_fields_from_chunks(pdf_chunks, micro)
            results.append((pdf_path.name, {"chunks": pdf_chunks, "microscopy": micro}))

        # Collect unique non-tiny image xrefs across pages
        seen_xrefs: set[int] = set()
        xrefs_to_inspect: list[tuple[int, int]] = []
        max_pages = min(len(doc), 50)
        for pno in range(max_pages):
            page = doc[pno]
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                w, h = img_info[2], img_info[3]
                if xref in seen_xrefs or min(w, h) < 64:
                    continue
                seen_xrefs.add(xref)
                xrefs_to_inspect.append((w * h, xref))
        xrefs_to_inspect.sort(reverse=True)

        for _, xref in xrefs_to_inspect[:max_xobjects]:
            try:
                extracted = doc.extract_image(xref)
            except Exception:
                continue
            if not extracted or not extracted.get("image"):
                continue
            ext = "." + str(extracted.get("ext", "bin")).lower()
            raw = extracted["image"]
            meta = _extract_image_metadata(raw, ext)
            # Also inspect any /Metadata stream attached directly to the XObject
            try:
                mkey = doc.xref_get_key(xref, "Metadata")
                if mkey and mkey[0] == "xref":
                    mxref = int(mkey[1].split()[0])
                    mstream = doc.xref_stream(mxref)
                    if mstream:
                        meta["chunks"]["pdf:xobj:Metadata"] = mstream.decode(
                            "utf-8", errors="replace"
                        )[:40000]
                        _parse_microscopy_fields_from_chunks(
                            {"pdf:xobj:Metadata": meta["chunks"]["pdf:xobj:Metadata"]},
                            meta["microscopy"],
                        )
            except Exception:
                pass
            if meta["chunks"]:
                results.append((f"{pdf_path.name}#xref{xref}{ext}", meta))
    except Exception:
        return results
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
        shrink_store()
    return results


def _condition_role(text: str) -> str | None:
    has_ctrl = bool(CONTROL_CONDITION_RX.search(text))
    has_trt = bool(TREATED_CONDITION_RX.search(text))
    if has_ctrl and not has_trt:
        return "control"
    if has_trt and not has_ctrl:
        return "treated"
    return None


def _extract_timepoint_hours(text: str) -> float | None:
    """Return a single unambiguous claimed biological timepoint in hours, or None."""
    found: set[float] = set()
    for m in TIMEPOINT_RX.finditer(text):
        d1, d2, h1, w1 = m.groups()
        if d1 is not None:
            found.add(float(d1) * 24.0)
        elif d2 is not None:
            found.add(float(d2) * 24.0)
        elif h1 is not None:
            found.add(float(h1))
        elif w1 is not None:
            found.add(float(w1) * 168.0)
    if len(found) == 1:
        return next(iter(found))
    return None


def _extract_channel(text: str, micro: dict[str, Any]) -> str | None:
    if micro.get("channel"):
        m = CHANNEL_RX.search(str(micro["channel"]))
        return (m.group(1).lower() if m else str(micro["channel"]).strip().lower())
    chs = []
    for im in micro.get("ome_images") or []:
        chs.extend(im.get("channels") or [])
    if len(set(c.lower() for c in chs if c)) == 1:
        return chs[0].lower()
    m = CHANNEL_RX.search(text)
    return m.group(1).lower() if m else None


def scan_metadata_provenance(
    files: Iterable[Path | str],
    *,
    xml_text: str = "",
    captions_by_file: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run Rule 1: AI provenance + microscopy acquisition metadata contradictions."""
    paths = [Path(f) for f in files]
    captions = captions_by_file or {}
    is_ai_topic_paper = bool(AI_TOPIC_EXCLUSION_RX.search(xml_text or ""))

    hits: list[dict[str, Any]] = []
    seen_ai_files: set[str] = set()
    micro_records: list[dict[str, Any]] = []

    for p in paths:
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        entries: list[tuple[str, dict[str, Any]]] = []
        if ext in IMAGE_EXTS:
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            entries.append((p.name, _extract_image_metadata(raw, ext)))
        elif ext == ".pdf":
            entries.extend(_extract_pdf_metadata_and_xobjects(p))
        else:
            continue

        cap = _lookup_caption(p, captions)
        is_ai_caption = bool(AI_TOPIC_EXCLUSION_RX.search(cap))

        for label_name, meta in entries:
            chunks: dict[str, str] = meta["chunks"]
            micro: dict[str, Any] = meta["microscopy"]

            # --- 1A. AI Generation / Generative Fill provenance ---
            if not is_ai_topic_paper and not is_ai_caption and label_name not in seen_ai_files:
                matched_sigs: list[dict[str, Any]] = []
                best_score = 0.0
                for chunk_key, chunk_val in chunks.items():
                    if not chunk_val:
                        continue
                    for sig_name, rx, sig_score in AI_METADATA_SIGNATURES:
                        m = rx.search(chunk_val)
                        if m:
                            start = max(0, m.start() - 60)
                            end = min(len(chunk_val), m.end() + 80)
                            excerpt = re.sub(r"\s+", " ", chunk_val[start:end]).strip()
                            matched_sigs.append(
                                {
                                    "signature": sig_name,
                                    "chunk": chunk_key,
                                    "match": m.group(0)[:120],
                                    "excerpt": excerpt[:220],
                                }
                            )
                            best_score = max(best_score, sig_score)
                if matched_sigs:
                    seen_ai_files.add(label_name)
                    hits.append(
                        {
                            "rule": "microscopy_ai_or_provenance_metadata",
                            "module": MODULE,
                            "tier": "high",
                            "score": round(best_score, 3),
                            "file": p.name,
                            "summary": (
                                f"Explicit AI generation/editing metadata ({matched_sigs[0]['signature']}) "
                                f"found in {label_name}"
                            ),
                            "evidence": {
                                "subtype": "ai_generation_provenance",
                                "asset": label_name,
                                "signatures": matched_sigs[:5],
                            },
                        }
                    )

            # Collect microscopy-tagged records (only for image files or microscopy-tagged XObjects)
            has_acq_tag = (
                micro["is_microscopy_tagged"]
                or micro["exposure_ms"] is not None
                or micro["gain"] is not None
                or micro["laser_power"] is not None
                or micro["physical_size_x"] is not None
                or micro["acquisition_date"] is not None
                or bool(micro["original_filename"])
            )
            if has_acq_tag and (ext in IMAGE_EXTS or "#xref" in label_name):
                micro_records.append(
                    {
                        "path": p,
                        "asset": label_name,
                        "caption": cap,
                        "micro": micro,
                        "role": _condition_role(f"{p.stem} {cap}"),
                        "channel": _extract_channel(f"{p.stem} {cap}", micro),
                        "timepoint_h": _extract_timepoint_hours(p.stem)
                        if _extract_timepoint_hours(p.stem) is not None
                        else _extract_timepoint_hours(cap),
                    }
                )

    # --- 1B. Microscopy acquisition contradictions ---
    # 1B-i: Single-file embedded original filename contradicting file/caption role
    for rec in micro_records:
        orig = rec["micro"].get("original_filename")
        if not orig or GENERIC_FILENAME_RX.match(orig):
            continue
        orig_role = _condition_role(orig)
        claimed_role = _condition_role(rec["path"].stem) or rec["role"]
        if orig_role and claimed_role and orig_role != claimed_role:
            hits.append(
                {
                    "rule": "microscopy_ai_or_provenance_metadata",
                    "module": MODULE,
                    "tier": "high",
                    "score": 0.94,
                    "file": rec["path"].name,
                    "summary": (
                        f"Embedded original microscopy filename '{orig}' ({orig_role}) "
                        f"contradicts claimed condition ({claimed_role}) in {rec['asset']}"
                    ),
                    "evidence": {
                        "subtype": "microscopy_label_contradiction",
                        "asset": rec["asset"],
                        "embedded_original_filename": orig,
                        "embedded_role": orig_role,
                        "claimed_role": claimed_role,
                    },
                }
            )

    # Pairwise checks when >= 2 microscopy records exist
    if len(micro_records) >= 2:
        # 1B-ii: Identical non-generic embedded original source filename across two different figures/conditions
        by_orig: dict[str, list[dict[str, Any]]] = {}
        for rec in micro_records:
            orig = rec["micro"].get("original_filename")
            if orig and not GENERIC_FILENAME_RX.match(orig) and len(orig) >= 6:
                by_orig.setdefault(orig.lower(), []).append(rec)
        for orig_low, group in by_orig.items():
            # Distinct files only
            distinct = []
            seen_p: set[str] = set()
            for r in group:
                if r["path"].name not in seen_p:
                    seen_p.add(r["path"].name)
                    distinct.append(r)
            if len(distinct) >= 2:
                roles = {r["role"] for r in distinct if r["role"]}
                if len(roles) >= 2:
                    a, b = distinct[0], distinct[1]
                    hits.append(
                        {
                            "rule": "microscopy_ai_or_provenance_metadata",
                            "module": MODULE,
                            "tier": "high",
                            "score": 0.96,
                            "file": a["path"].name,
                            "summary": (
                                f"Two figures with opposing conditions ({a['role']} vs {b['role']}) "
                                f"share identical embedded source filename '{a['micro']['original_filename']}'"
                            ),
                            "evidence": {
                                "subtype": "microscopy_duplicate_source_filename",
                                "file_a": a["asset"],
                                "role_a": a["role"],
                                "file_b": b["asset"],
                                "role_b": b["role"],
                                "embedded_original_filename": a["micro"]["original_filename"],
                            },
                        }
                    )

        # 1B-iii: Contradictory ExposureTime / Gain / LaserPower on compared conditions
        exposure_reported = False
        for a, b in combinations(micro_records, 2):
            if exposure_reported:
                break
            if a["path"] == b["path"]:
                continue
            if not (a["role"] and b["role"] and a["role"] != b["role"]):
                continue
            # Must not be different fluorescence channels
            if a["channel"] and b["channel"] and a["channel"] != b["channel"]:
                continue
            # Exclude explicit multi-exposure / calibration captions
            if MULTI_EXPOSURE_CAPTION_RX.search(a["caption"]) or MULTI_EXPOSURE_CAPTION_RX.search(b["caption"]):
                continue
            # Require at least one microscopy-specific indicator (not casual DSLR photo unless microscopy tagged)
            if not (
                a["micro"]["is_microscopy_tagged"]
                or b["micro"]["is_microscopy_tagged"]
                or a["channel"]
                or b["channel"]
                or re.search(r"microscop|fluorescen|confocal|if\b|ihc\b", f"{a['caption']} {b['caption']}", re.I)
            ):
                continue

            for field, label in (
                ("exposure_ms", "ExposureTime (ms)"),
                ("gain", "Gain"),
                ("laser_power", "LaserPower"),
            ):
                va = a["micro"].get(field)
                vb = b["micro"].get(field)
                if va is None or vb is None or min(va, vb) <= 0:
                    continue
                ratio = max(va, vb) / min(va, vb)
                if ratio >= 2.5:
                    exposure_reported = True
                    hits.append(
                        {
                            "rule": "microscopy_ai_or_provenance_metadata",
                            "module": MODULE,
                            "tier": "high",
                            "score": 0.93,
                            "file": a["path"].name,
                            "summary": (
                                f"{label} differs by {ratio:.2f}x between {a['role']} ({a['asset']}: {va:.3g}) "
                                f"and {b['role']} ({b['asset']}: {vb:.3g})"
                            ),
                            "evidence": {
                                "subtype": "microscopy_exposure_gain_conflict",
                                "parameter": field,
                                "ratio": round(ratio, 3),
                                "file_a": a["asset"],
                                "role_a": a["role"],
                                "value_a": round(float(va), 4),
                                "file_b": b["asset"],
                                "role_b": b["role"],
                                "value_b": round(float(vb), 4),
                                "channel": a["channel"] or b["channel"],
                            },
                        }
                    )
                    break

        # 1B-iv: Impossible acquisition timestamps on claimed multi-day live time-course
        ts_reported = False
        is_live_paper = bool(LIVE_IMAGING_RX.search(xml_text or ""))
        is_fixed_paper = bool(FIXED_SAMPLE_RX.search(xml_text or ""))
        for a, b in combinations(micro_records, 2):
            if ts_reported:
                break
            if a["path"] == b["path"]:
                continue
            ta, tb = a["timepoint_h"], b["timepoint_h"]
            da, db = a["micro"].get("acquisition_date"), b["micro"].get("acquisition_date")
            if ta is None or tb is None or da is None or db is None:
                continue
            claimed_diff_h = abs(tb - ta)
            if claimed_diff_h < 24.0:
                continue
            # Ensure a is earlier claimed timepoint
            if ta > tb:
                a, b = b, a
                ta, tb = tb, ta
                da, db = db, da

            actual_diff_s = (db - da).total_seconds()
            actual_diff_h = actual_diff_s / 3600.0
            pair_cap = f"{a['caption']} {b['caption']}"
            is_live_pair = is_live_paper or bool(LIVE_IMAGING_RX.search(pair_cap))
            is_fixed_pair = (not is_live_pair) and (
                is_fixed_paper or bool(FIXED_SAMPLE_RX.search(pair_cap))
            )

            contradiction_kind = None
            if is_live_pair and abs(actual_diff_s) <= 600:
                contradiction_kind = "collapsed_live_timecourse_timestamp"
            elif actual_diff_h <= -24.0 and not is_fixed_pair:
                contradiction_kind = "reversed_chronological_timestamp"

            if contradiction_kind:
                ts_reported = True
                hits.append(
                    {
                        "rule": "microscopy_ai_or_provenance_metadata",
                        "module": MODULE,
                        "tier": "high",
                        "score": 0.92,
                        "file": a["path"].name,
                        "summary": (
                            f"Acquisition timestamp contradiction ({contradiction_kind}): "
                            f"claimed {ta:g}h ({da.isoformat()}) vs {tb:g}h ({db.isoformat()})"
                        ),
                        "evidence": {
                            "subtype": contradiction_kind,
                            "file_a": a["asset"],
                            "claimed_hours_a": ta,
                            "timestamp_a": da.isoformat(),
                            "file_b": b["asset"],
                            "claimed_hours_b": tb,
                            "timestamp_b": db.isoformat(),
                            "claimed_diff_hours": claimed_diff_h,
                            "actual_diff_hours": round(actual_diff_h, 3),
                            "live_imaging_context": is_live_pair,
                        },
                    }
                )

    return hits


# ---------------------------------------------------------------------------
# Shared panel & blot-strip extraction helpers
# ---------------------------------------------------------------------------


def _load_bgr(
    image_or_path: Path | str | np.ndarray, *, max_dim: int = 3600
) -> tuple[np.ndarray | None, str]:
    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            img = cv.cvtColor(arr, cv.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            img = cv.cvtColor(arr, cv.COLOR_BGRA2BGR)
        else:
            img = arr
        name = "array"
    else:
        path = Path(image_or_path)
        name = path.name
        img = None
        # For TIFFs, use PIL first to avoid OpenCV errors on 5-channel/CMYK/huge scans
        if path.suffix.lower() in (".tif", ".tiff"):
            try:
                old_max = Image.MAX_IMAGE_PIXELS
                Image.MAX_IMAGE_PIXELS = 250_000_000
                try:
                    with Image.open(path) as im:
                        w0, h0 = im.size
                        if max(w0, h0) > max_dim:
                            scale = max_dim / float(max(w0, h0))
                            im = im.resize(
                                (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
                                Image.Resampling.BILINEAR,
                            )
                        img = cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR)
                finally:
                    Image.MAX_IMAGE_PIXELS = old_max
            except Exception:
                img = None
        if img is None:
            img = cv.imread(str(path), cv.IMREAD_COLOR)
        if img is None:
            try:
                with Image.open(path) as im:
                    w0, h0 = im.size
                    if max(w0, h0) > max_dim:
                        scale = max_dim / float(max(w0, h0))
                        im = im.resize(
                            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
                            Image.Resampling.BILINEAR,
                        )
                    img = cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR)
            except Exception:
                return None, name

    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv.INTER_AREA,
        )
    return img, name


def _split_box_by_gutters(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    min_w: int = 48,
    min_h: int = 16,
    white_thresh: int = 242,
    black_thresh: int = 4,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a composite region along uniform white/black gutters."""
    if depth >= 4:
        return [box]
    x0, y0, w, h = box
    crop = gray[y0 : y0 + h, x0 : x0 + w]

    def _segments(is_gutter: np.ndarray, min_len: int) -> list[tuple[int, int]]:
        segs: list[tuple[int, int]] = []
        start = None
        for idx, flag in enumerate(is_gutter):
            if not flag and start is None:
                start = idx
            elif flag and start is not None:
                if idx - start >= min_len:
                    segs.append((start, idx))
                start = None
        if start is not None and len(is_gutter) - start >= min_len:
            segs.append((start, len(is_gutter)))
        return segs

    row_g = ((crop >= white_thresh).mean(axis=1) >= 0.94) | ((crop <= black_thresh).mean(axis=1) >= 0.98)
    col_g = ((crop >= white_thresh).mean(axis=0) >= 0.94) | ((crop <= black_thresh).mean(axis=0) >= 0.98)
    y_segs = _segments(row_g, min_h)
    x_segs = _segments(col_g, min_w)

    if len(y_segs) <= 1 and len(x_segs) <= 1:
        # Still trim outer uniform gutter margins if present
        ys, ye = y_segs[0] if y_segs else (0, h)
        xs, xe = x_segs[0] if x_segs else (0, w)
        if xe - xs >= min_w and ye - ys >= min_h:
            return [(x0 + xs, y0 + ys, xe - xs, ye - ys)]
        return []

    out: list[tuple[int, int, int, int]] = []
    for ys, ye in (y_segs or [(0, h)]):
        for xs, xe in (x_segs or [(0, w)]):
            sub = (x0 + xs, y0 + ys, xe - xs, ye - ys)
            if sub == box:
                out.append(sub)
            else:
                out.extend(
                    _split_box_by_gutters(
                        gray,
                        sub,
                        min_w=min_w,
                        min_h=min_h,
                        white_thresh=white_thresh,
                        black_thresh=black_thresh,
                        depth=depth + 1,
                    )
                )
    return out


def _extract_candidate_panels(
    bgr: np.ndarray, *, min_w: int = 64, min_h: int = 24
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract photographic / blot / microscopy panels from a composite figure."""
    h, w = bgr.shape[:2]
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)

    factor = max(1, int(math.ceil(max(h, w) / 1600)))
    thumb = (
        cv.resize(gray, (max(1, w // factor), max(1, h // factor)), interpolation=cv.INTER_AREA)
        if factor > 1
        else gray
    )
    ink = (thumb < 242).astype(np.uint8) * 255
    opened = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        cx, cy, cw, ch = cv.boundingRect(c)
        bw = min(w - cx * factor, cw * factor)
        bh = min(h - cy * factor, ch * factor)
        if bw < min_w or bh < min_h:
            continue
        if cv.contourArea(c) < 0.45 * cw * ch:
            continue
        if float(ink[cy : cy + ch, cx : cx + cw].mean()) < 140.0:
            continue
        bx = min(w - 1, cx * factor)
        by = min(h - 1, cy * factor)
        raw_boxes.append((bx, by, bw, bh))

    if not raw_boxes:
        raw_boxes = [(0, 0, w, h)]

    refined: list[tuple[int, int, int, int]] = []
    for box in raw_boxes:
        refined.extend(_split_box_by_gutters(gray, box, min_w=min_w, min_h=min_h))

    panels: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for bx, by, bw, bh in sorted(refined, key=lambda b: (b[1], b[0])):
        if bw < min_w or bh < min_h:
            continue
        panels.append(((bx, by, bw, bh), bgr[by : by + bh, bx : bx + bw]))
    return panels


# ---------------------------------------------------------------------------
# Rule 2: inpainting_noise_deadzone
# ---------------------------------------------------------------------------


def _local_std_map(gray: np.ndarray, ksize: int = 7) -> np.ndarray:
    f = gray.astype(np.float32)
    m = cv.boxFilter(f, cv.CV_32F, (ksize, ksize), borderType=cv.BORDER_REPLICATE)
    m2 = cv.boxFilter(f * f, cv.CV_32F, (ksize, ksize), borderType=cv.BORDER_REPLICATE)
    return np.sqrt(np.maximum(0.0, m2 - m * m))


def _jpeg_blockiness(gray: np.ndarray) -> float:
    """Ratio of absolute differences on 8-pixel boundaries vs interior steps."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return 1.0
    f = gray.astype(np.float32)
    dx = np.abs(np.diff(f, axis=1))
    dy = np.abs(np.diff(f, axis=0))
    bx = dx[:, 7::8]
    ix = np.delete(dx, slice(7, None, 8), axis=1)
    by = dy[7::8, :]
    iy = np.delete(dy, slice(7, None, 8), axis=0)
    b_mean = 0.5 * (float(bx.mean()) + float(by.mean()))
    i_mean = 0.5 * (float(ix.mean()) + float(iy.mean()))
    return b_mean / max(i_mean, 0.25)


def _hf_residual(gray: np.ndarray) -> np.ndarray:
    """Absolute high-frequency pixel-to-pixel residual (immune to smooth illumination)."""
    f = gray.astype(np.float32)
    return np.abs(f - cv.GaussianBlur(f, (3, 3), 0.8))


def _is_noisy_experimental_panel(
    crop: np.ndarray, gray: np.ndarray, std7: np.ndarray, hf: np.ndarray
) -> tuple[bool, float, float, float]:
    """Strict gate: accept only continuous-tone noisy blot/gel/microscopy panels.

    Returns (ok, sigma_bg, panel_bg_med, panel_bg_hf_mad).
    """
    h, w = gray.shape
    if min(h, w) < 40 or w * h < 4800:
        return False, 0.0, 0.0, 0.0

    # Trim outer 4% border when measuring panel noise characteristics
    my = max(3, int(round(0.04 * h)))
    mx = max(3, int(round(0.04 * w)))
    inner_g = gray[my : h - my, mx : w - mx]
    inner_s = std7[my : h - my, mx : w - mx]
    inner_hf = hf[my : h - my, mx : w - mx]
    if inner_g.size < 2000:
        return False, 0.0, 0.0, 0.0

    # Reject white-background plots/charts/tables and pure-black-clipped frames
    if float((inner_g >= 246).mean()) > 0.30:
        return False, 0.0, 0.0, 0.0
    if float((inner_g <= 6).mean()) > 0.55:
        return False, 0.0, 0.0, 0.0

    # Reject discrete/dithered/halftone graphics (too few distinct gray levels)
    hist = np.bincount(inner_g.ravel(), minlength=256)
    unique_levels = int((hist > 0).sum())
    if unique_levels < 30:
        return False, 0.0, 0.0, 0.0
    top3_frac = float(np.sort(hist)[-3:].sum()) / float(inner_g.size)
    if top3_frac > 0.35:
        return False, 0.0, 0.0, 0.0

    # Reject discrete-palette diagrams/heatmaps/schematics
    sigma_bg = float(np.median(inner_s))
    if sigma_bg < 2.2:
        return False, sigma_bg, 0.0, 0.0
    p25_std = float(np.percentile(inner_s, 25))
    if p25_std < 1.1:
        return False, sigma_bg, 0.0, 0.0
    noisy_frac = float((inner_s >= 1.5).mean())
    if noisy_frac < 0.65:
        return False, sigma_bg, 0.0, 0.0

    # Exact zero-gradient fraction (flat vector graphics / charts have huge flat areas)
    dx = np.abs(np.diff(inner_g.astype(np.int16), axis=1))
    dy = np.abs(np.diff(inner_g.astype(np.int16), axis=0))
    zero_grad = float(((dx[:-1, :] == 0) & (dy[:, :-1] == 0)).mean())
    if zero_grad > 0.16:
        return False, sigma_bg, 0.0, 0.0

    # Reject pseudo-color heatmaps / segmentation masks / vivid multi-hue charts
    panel_bg_med = float(np.median(inner_g))
    if crop.ndim == 3:
        inner_bgr = crop[my : h - my, mx : w - mx]
        chroma = inner_bgr.max(axis=2).astype(np.int16) - inner_bgr.min(axis=2).astype(np.int16)
        vivid_bright = ((chroma >= 60) & (inner_g >= 110)).mean()
        if float(vivid_bright) > 0.25:
            return False, sigma_bg, panel_bg_med, 0.0
        if float(np.percentile(chroma, 75)) > 48.0:
            # Allow dark single-channel fluorescence only if dark background; reject bright colormaps
            if panel_bg_med > 70.0:
                return False, sigma_bg, panel_bg_med, 0.0
        bg_tone_mask = (np.abs(inner_g.astype(np.float32) - panel_bg_med) <= 22.0) & (chroma <= 25)
    else:
        bg_tone_mask = np.abs(inner_g.astype(np.float32) - panel_bg_med) <= 22.0

    # Measure genuine high-frequency pixel-to-pixel background grain (rules out smooth brightfield/IHC glass!)
    if int(bg_tone_mask.sum()) >= 200:
        panel_bg_hf_mad = float(np.median(inner_hf[bg_tone_mask]) * 1.4826)
    else:
        panel_bg_hf_mad = float(np.median(inner_hf) * 1.4826)
    if panel_bg_hf_mad < 1.8:
        return False, sigma_bg, panel_bg_med, panel_bg_hf_mad

    return True, sigma_bg, panel_bg_med, panel_bg_hf_mad


def _build_text_stroke_mask(gray: np.ndarray) -> np.ndarray:
    """Detect high-contrast text glyphs, scale bars, and overlaid graphic lines."""
    h, w = gray.shape
    side = min(h, w)
    ksize = max(5, min(15, (side // 10) | 1))
    med = cv.medianBlur(gray, ksize)
    diff = cv.absdiff(gray, med)
    extreme = (gray >= 235) | (gray <= 20)
    ink = ((diff >= 50) & extreme).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    if len(stats) <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    bw = stats[:, cv.CC_STAT_WIDTH].astype(np.float32)
    bh = stats[:, cv.CC_STAT_HEIGHT].astype(np.float32)
    area = stats[:, cv.CC_STAT_AREA].astype(np.float32)
    fill = area / np.maximum(bw * bh, 1.0)
    short = np.minimum(bw, bh)
    long_ = np.maximum(bw, bh)
    is_bar = (short <= max(6, 0.04 * side)) & (long_ >= 3.0 * short) & (long_ >= 10)
    is_glyph = (area >= 6) & (area <= 0.10 * h * w) & ((fill < 0.65) | (long_ >= 2.5 * short))
    keep = is_bar | is_glyph
    keep[0] = False
    mask = keep[labels].astype(np.uint8) * 255
    return cv.dilate(mask, np.ones((13, 13), np.uint8))


def scan_inpainting_deadzone(
    image_or_path: Path | str | np.ndarray,
    *,
    is_lossless: bool | None = None,
    file_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run Rule 2: detect selective flat/smooth erasure patches in noisy blots/micrographs."""
    bgr, default_name = _load_bgr(image_or_path)
    if bgr is None:
        return []
    fname = file_name or default_name
    if is_lossless is None:
        ext = Path(fname).suffix.lower() if fname else ""
        is_lossless = ext in LOSSLESS_EXTS

    H, W = bgr.shape[:2]
    # Skip tiny low-res JPEG thumbnails
    if not is_lossless and max(H, W) < 550:
        return []

    panels = _extract_candidate_panels(bgr, min_w=72, min_h=44)
    hits: list[dict[str, Any]] = []

    for pbox, crop in panels:
        px, py, pw, ph = pbox
        if not is_lossless and min(pw, ph) < 70:
            continue
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        std7 = _local_std_map(gray, 7)
        hf = _hf_residual(gray)

        ok, sigma_bg, panel_bg_med, panel_bg_hf_mad = _is_noisy_experimental_panel(
            crop, gray, std7, hf
        )
        if not ok:
            continue

        # Measure JPEG blockiness to dynamically tighten thresholds on heavily quantized JPEGs
        blockiness = _jpeg_blockiness(gray) if not is_lossless else 1.0
        if not is_lossless and blockiness > 1.45 and sigma_bg < 4.5:
            continue

        std3 = _local_std_map(gray, 3)
        # Seed core: local 7x7 std drops to near-zero while strict mid-gray (not lifted-black or brightfield glass)
        core_thresh = min(0.55 if is_lossless else 0.35, 0.08 * sigma_bg)
        mid_tone = (gray >= 42) & (gray <= 228)
        core_mask = ((std7 < core_thresh) & mid_tone).astype(np.uint8)
        if int(core_mask.sum()) < 80:
            continue

        panel_chroma = (
            crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
            if crop.ndim == 3
            else np.zeros_like(gray, dtype=np.int16)
        )

        # Exclude text glyphs, scale bars, and panel borders
        stroke_mask = _build_text_stroke_mask(gray)
        border_y = max(8, int(round(0.035 * ph)))
        border_x = max(8, int(round(0.035 * pw)))

        num_labels, labels, stats, _ = cv.connectedComponentsWithStats(core_mask, connectivity=8)
        best_panel_hit: dict[str, Any] | None = None

        min_area = 300 if is_lossless else (600 if blockiness <= 1.25 else 850)
        min_ring_std = max(2.5, 0.55 * sigma_bg) if is_lossless else max(4.0, 0.65 * sigma_bg)
        min_ring_hf = 2.0 if is_lossless else 2.4
        min_side_hf = 1.6 if is_lossless else 1.9

        for cid in range(1, num_labels):
            core_area = int(stats[cid, cv.CC_STAT_AREA])
            if core_area < 80:
                continue

            # Recover full flat patch boundary (compensating for the 3px shrink of 7x7 window)
            comp_core = (labels == cid).astype(np.uint8)
            core_vals = gray[comp_core > 0]
            core_med = float(np.median(core_vals))
            grown = cv.dilate(comp_core, np.ones((7, 7), np.uint8))
            flat_tol = 3.0 if is_lossless else 2.5
            patch_mask = (
                (grown > 0)
                & (std3 <= max(0.9, 0.12 * sigma_bg))
                & (np.abs(gray.astype(np.float32) - core_med) <= flat_tol)
                & mid_tone
            ).astype(np.uint8)
            # Keep only component connected to core
            _, plab = cv.connectedComponents(patch_mask, connectivity=8)
            core_lids = np.unique(plab[comp_core > 0])
            core_lids = core_lids[core_lids > 0]
            if len(core_lids) == 0:
                continue
            region = np.isin(plab, core_lids).astype(np.uint8)
            area = int(region.sum())
            if area < min_area:
                continue
            # Reject huge regions (> 25% of panel) which are background/canvas rather than selective erasure
            if area > 0.25 * pw * ph:
                continue

            ys, xs = np.nonzero(region)
            rx1, rx2 = int(xs.min()), int(xs.max()) + 1
            ry1, ry2 = int(ys.min()), int(ys.max()) + 1
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw < 14 or rh < 14:
                continue

            # Must be strictly interior (away from panel borders)
            if rx1 < border_x or ry1 < border_y or rx2 > pw - border_x or ry2 > ph - border_y:
                continue

            # Reject vivid colored overlays / segmentation masks / heatmap cells
            dz_chroma = float(panel_chroma[region > 0].mean())
            if dz_chroma > 22.0:
                continue

            # Reject if overlapping text/scale-bar overlays
            if int((region & (stroke_mask > 0)).sum()) > 0.02 * area:
                continue
            # Check bounding box for enclosed high-contrast strokes (e.g. text inside a gray label box)
            bbox_crop = gray[ry1:ry2, rx1:rx2]
            enclosed_strokes = float((np.abs(bbox_crop.astype(np.float32) - core_med) > 38.0).mean())
            if enclosed_strokes > 0.02:
                continue

            # Shape compactness: real box/brush cover-ups have high solidity
            cnts, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            hull = cv.convexHull(max(cnts, key=cv.contourArea))
            hull_area = max(float(cv.contourArea(hull)), 1.0)
            solidity = float(area) / hull_area
            extent = float(area) / float(rw * rh)
            if solidity < 0.78 or extent < 0.55:
                continue

            # Interior flatness & strict mid-gray verification
            region_vals = gray[region > 0].astype(np.float32)
            mean_in = float(region_vals.mean())
            std_in = float(region_vals.std())
            core_std7_med = float(np.median(std7[comp_core > 0]))
            dz_hf_mad = float(np.median(hf[region > 0]) * 1.4826)
            if not (45.0 <= mean_in <= 226.0):
                continue
            if std_in > min(1.0, 0.12 * sigma_bg):
                continue
            if core_std7_med >= 0.08 * sigma_bg or dz_hf_mad > 0.18:
                continue

            # Must also match the panel's overall background tone (rejects lifted-black overexposed bands!)
            if abs(mean_in - panel_bg_med) > 38.0:
                continue

            # Surrounding ring analysis (4 to 13 px outside patch)
            ring_outer = cv.dilate(region, np.ones((25, 25), np.uint8))
            ring_inner = cv.dilate(region, np.ones((7, 7), np.uint8))
            ring = (ring_outer > 0) & (ring_inner == 0)
            if int(ring.sum()) < 150:
                continue
            ring_vals = gray[ring].astype(np.float32)
            ring_med = float(np.median(ring_vals))
            ring_std7 = float(np.median(std7[ring]))

            # Intensity MUST tightly match surrounding background (rules out bands, label boxes, bars)
            intensity_diff = abs(mean_in - ring_med)
            if intensity_diff > min(14.0, max(6.0, 1.8 * sigma_bg)):
                continue

            # Surrounding ring must have genuine gel/microscopy grain (both std7 AND background-only HF grain!)
            if ring_std7 < min_ring_std:
                continue
            bg_tone_px = (np.abs(gray.astype(np.float32) - ring_med) <= 18.0) & (panel_chroma <= 25)
            ring_bg = ring & bg_tone_px
            if int(ring_bg.sum()) < 80:
                continue
            ring_bg_hf_mad = float(np.median(hf[ring_bg]) * 1.4826)
            if ring_bg_hf_mad < min_ring_hf:
                continue
            # Reject ordered-dithered / palette-quantized scans where most ring pixels sit on a single flat level
            ring_bg_vals = gray[ring_bg].astype(np.float32)
            if float((np.abs(ring_bg_vals - ring_med) <= 1.5).mean()) > 0.45:
                continue

            hf_ratio = ring_bg_hf_mad / max(dz_hf_mad, 0.04)
            variance_ratio = ring_std7 / max(core_std7_med, 0.04)
            if variance_ratio < 14.0 or hf_ratio < 12.0:
                continue

            # ALL 4 directional sides of the ring must carry genuine background HF grain
            # (eliminates smooth brightfield tissue/glass near a single border, scale bar, or cell wall!)
            pad = 12
            sides_std: list[float] = []
            sides_hf: list[float] = []
            for sy1, sy2, sx1, sx2 in (
                (max(0, ry1 - pad), max(0, ry1 - 2), rx1, rx2),  # top
                (min(ph, ry2 + 2), min(ph, ry2 + pad), rx1, rx2),  # bottom
                (ry1, ry2, max(0, rx1 - pad), max(0, rx1 - 2)),  # left
                (ry1, ry2, min(pw, rx2 + 2), min(pw, rx2 + pad)),  # right
            ):
                strip_s = std7[sy1:sy2, sx1:sx2]
                sides_std.append(float(np.median(strip_s)) if strip_s.size >= 24 else 0.0)
                sm = bg_tone_px[sy1:sy2, sx1:sx2]
                if int(sm.sum()) >= 20:
                    sides_hf.append(float(np.median(hf[sy1:sy2, sx1:sx2][sm]) * 1.4826))
                else:
                    sides_hf.append(0.0)

            if sum(1 for s in sides_hf if s >= min_side_hf) < 4:
                continue

            # Additional JPEG guard: require near-exact flat constant fill or sharp rectangularity
            if not is_lossless:
                if not ((std_in <= 0.35 and variance_ratio >= 20.0) or (extent >= 0.78 and variance_ratio >= 25.0)):
                    continue

            score = min(
                0.98,
                0.86
                + 0.04 * min(1.0, (variance_ratio - 14.0) / 30.0)
                + 0.04 * min(1.0, area / 1200.0)
                + (0.04 if extent >= 0.80 else 0.0),
            )
            cand = {
                "rule": "inpainting_noise_deadzone",
                "module": MODULE,
                "tier": "high",
                "score": round(score, 3),
                "file": fname,
                "summary": (
                    f"Interior flat noise dead-zone ({rw}x{rh} px, area={area} px, "
                    f"core_std={core_std7_med:.2f} vs ring_std={ring_std7:.2f}, "
                    f"ring_hf={ring_bg_hf_mad:.2f} vs dz_hf={dz_hf_mad:.2f}, "
                    f"ratio={variance_ratio:.1f}x) inside noisy panel of {fname}"
                ),
                "evidence": {
                    "panel_box": [px, py, pw, ph],
                    "deadzone_box": [px + rx1, py + ry1, rw, rh],
                    "area_px": area,
                    "solidity": round(solidity, 3),
                    "extent": round(extent, 3),
                    "mean_intensity_inside": round(mean_in, 2),
                    "std_intensity_inside": round(std_in, 3),
                    "deadzone_chroma": round(dz_chroma, 2),
                    "core_local_std7": round(core_std7_med, 3),
                    "deadzone_hf_mad": round(dz_hf_mad, 3),
                    "ring_median_intensity": round(ring_med, 2),
                    "panel_bg_median": round(panel_bg_med, 2),
                    "intensity_diff_from_ring": round(intensity_diff, 2),
                    "ring_local_std7": round(ring_std7, 3),
                    "ring_bg_hf_mad": round(ring_bg_hf_mad, 3),
                    "panel_bg_std7": round(sigma_bg, 3),
                    "panel_bg_hf_mad": round(panel_bg_hf_mad, 3),
                    "variance_ratio": round(variance_ratio, 2),
                    "hf_grain_ratio": round(hf_ratio, 2),
                    "sides_local_std7": [round(s, 2) for s in sides_std],
                    "sides_bg_hf_mad": [round(s, 2) for s in sides_hf],
                    "is_lossless": bool(is_lossless),
                    "jpeg_blockiness": round(blockiness, 3),
                },
            }
            if best_panel_hit is None or cand["score"] > best_panel_hit["score"]:
                best_panel_hit = cand

        if best_panel_hit is not None:
            hits.append(best_panel_hit)

    return hits


# ---------------------------------------------------------------------------
# Rule 3: raw_blot_vs_main_mismatch
# ---------------------------------------------------------------------------


def _is_blot_like_strip(bgr_crop: np.ndarray) -> bool:
    """Return True if crop resembles a Western blot/gel strip with asymmetric band content."""
    h, w = bgr_crop.shape[:2]
    if w < 64 or h < 16:
        return False
    aspect = w / float(h)
    if aspect < 1.25 or aspect > 18.0:
        return False

    # Western blots are grayscale or monochrome chemiluminescence/fluorescence
    chroma = bgr_crop.max(axis=2).astype(np.int16) - bgr_crop.min(axis=2).astype(np.int16)
    if float(chroma.mean()) > 24.0:
        # Allow single-channel fluorescence blots (LI-COR green/red) where one channel dominates
        ch_stds = sorted(float(bgr_crop[:, :, c].std()) for c in range(3))
        if ch_stds[1] > 0.35 * max(ch_stds[2], 1e-6):
            return False

    gray = cv.cvtColor(bgr_crop, cv.COLOR_BGR2GRAY)
    # Trim 2px border for checks
    inner = gray[2:-2, 2:-2] if h > 8 and w > 8 else gray
    if float(inner.std()) < 10.0:
        return False
    # Reject white-background bar charts / tables / text strips
    if float((inner >= 246).mean()) > 0.65:
        return False
    if float((inner <= 6).mean()) > 0.80:
        return False
    # Must have continuous mid-tone shading (not crisp binary line art)
    mid_frac = float(((inner >= 15) & (inner <= 240)).mean())
    if mid_frac < 0.25:
        return False
    # Reject purely monotonic colorbars/gradients
    row_prof = inner.mean(axis=1)
    col_prof = inner.mean(axis=0)
    if float(col_prof.std()) < 3.5:
        return False
    if len(col_prof) >= 10 and float(col_prof.std()) > 1e-4:
        r_x = float(np.corrcoef(col_prof, np.arange(len(col_prof)))[0, 1])
        if abs(r_x) > 0.96:
            return False
    if len(row_prof) >= 6 and float(row_prof.std()) > 1e-4:
        r_y = float(np.corrcoef(row_prof, np.arange(len(row_prof)))[0, 1])
        if abs(r_y) > 0.96:
            return False
    return True


def _trim_strip_frame(gray: np.ndarray) -> np.ndarray:
    """Remove thin uniform pure-black/white border frames around a blot strip."""
    h, w = gray.shape
    t, b, l, r = 0, h, 0, w
    max_trim_y = min(4, h // 6)
    max_trim_x = min(4, w // 10)
    while t < max_trim_y and (float((gray[t, l:r] <= 12).mean()) > 0.85 or float((gray[t, l:r] >= 246).mean()) > 0.92):
        t += 1
    while h - b < max_trim_y and b - t > 12 and (float((gray[b - 1, l:r] <= 12).mean()) > 0.85 or float((gray[b - 1, l:r] >= 246).mean()) > 0.92):
        b -= 1
    while l < max_trim_x and (float((gray[t:b, l] <= 12).mean()) > 0.85 or float((gray[t:b, l] >= 246).mean()) > 0.92):
        l += 1
    while w - r < max_trim_x and r - l > 32 and (float((gray[t:b, r - 1] <= 12).mean()) > 0.85 or float((gray[t:b, r - 1] >= 246).mean()) > 0.92):
        r -= 1
    return gray[t:b, l:r]


def _extract_main_blot_strips(
    bgr: np.ndarray, file_name: str, *, max_strips: int = 16
) -> list[dict[str, Any]]:
    """Extract candidate Western blot strips from a main composite figure."""
    panels = _extract_candidate_panels(bgr, min_w=64, min_h=16)
    strips: list[dict[str, Any]] = []
    for box, crop in panels:
        if not _is_blot_like_strip(crop):
            continue
        gray = _trim_strip_frame(cv.cvtColor(crop, cv.COLOR_BGR2GRAY))
        if gray.shape[0] < 16 or gray.shape[1] < 60:
            continue
        # Score informativeness by band contrast * width
        score = float(gray.std()) * math.sqrt(float(gray.shape[0] * gray.shape[1]))
        strips.append(
            {
                "file": file_name,
                "box": list(box),
                "gray": gray,
                "priority": score,
            }
        )
    strips.sort(key=lambda s: s["priority"], reverse=True)
    return strips[:max_strips]


def _extract_raw_membranes(
    raw_files: list[Path], *, max_membranes: int = 28
) -> list[dict[str, Any]]:
    """Extract full-membrane grayscale bitmaps from supplemental raw-blot PDFs and images."""
    membranes: list[dict[str, Any]] = []
    for path in raw_files:
        if len(membranes) >= max_membranes:
            break
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            try:
                with Image.open(path) as im:
                    n_frames = min(getattr(im, "n_frames", 1), 15)
                    for fi in range(n_frames):
                        if len(membranes) >= max_membranes:
                            break
                        if n_frames > 1:
                            im.seek(fi)
                        rgb = np.asarray(im.convert("RGB"))
                        if min(rgb.shape[0], rgb.shape[1]) < 40 or max(rgb.shape[0], rgb.shape[1]) < 120:
                            continue
                        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
                        if float(gray.std()) < 6.0:
                            continue
                        membranes.append(
                            {
                                "file": path.name,
                                "page": fi + 1,
                                "gray": gray,
                            }
                        )
            except Exception:
                continue
        elif ext == ".pdf":
            doc = None
            try:
                doc = fitz.open(str(path))
                disable_struct_tree(doc)
                seen_xrefs: set[int] = set()
                max_pages = min(len(doc), 55)
                for pno in range(max_pages):
                    if len(membranes) >= max_membranes:
                        break
                    page = doc[pno]
                    imgs = page.get_images(full=True)
                    page_added = 0
                    for info in imgs:
                        if len(membranes) >= max_membranes:
                            break
                        xref, _, iw, ih = info[0], info[1], info[2], info[3]
                        if xref in seen_xrefs or iw < 100 or ih < 40:
                            continue
                        seen_xrefs.add(xref)
                        try:
                            ext_img = doc.extract_image(xref)
                            raw = ext_img.get("image")
                            if not raw:
                                continue
                            if str(ext_img.get("ext", "")).lower() in ("jp2", "jpx"):
                                with Image.open(io.BytesIO(raw)) as pil_im:
                                    dec = cv.cvtColor(np.asarray(pil_im.convert("RGB")), cv.COLOR_RGB2BGR)
                            else:
                                arr = np.frombuffer(raw, dtype=np.uint8)
                                dec = cv.imdecode(arr, cv.IMREAD_COLOR)
                                if dec is None:
                                    with Image.open(io.BytesIO(raw)) as pil_im:
                                        dec = cv.cvtColor(np.asarray(pil_im.convert("RGB")), cv.COLOR_RGB2BGR)
                            # Skip colorful non-blot plots/schematics on supplementary PDFs
                            chroma = float((dec.max(axis=2).astype(np.int16) - dec.min(axis=2).astype(np.int16)).mean())
                            gray = cv.cvtColor(dec, cv.COLOR_BGR2GRAY)
                            if float(gray.std()) < 6.0 or float((gray >= 246).mean()) > 0.88:
                                continue
                            if chroma > 38.0:
                                continue
                            membranes.append(
                                {
                                    "file": path.name,
                                    "page": pno + 1,
                                    "xref": xref,
                                    "gray": gray,
                                }
                            )
                            page_added += 1
                        except Exception:
                            continue
                    # Fallback: if page has blot keywords but no direct XObjects (guard against giant content streams)
                    if page_added == 0 and len(membranes) < max_membranes and len(imgs) > 0:
                        try:
                            if len(page.read_contents()) > 1_000_000:
                                continue
                            ptxt = page.get_text("text")[:1500]
                        except Exception:
                            continue
                        if BLOT_TEXT_RX.search(ptxt):
                            pix = page.get_pixmap(dpi=130, colorspace=fitz.csGRAY)
                            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
                            if float(gray.std()) >= 8.0 and float((gray >= 246).mean()) < 0.88:
                                membranes.append(
                                    {
                                        "file": path.name,
                                        "page": pno + 1,
                                        "gray": gray,
                                    }
                                )
            except Exception:
                continue
            finally:
                if doc is not None:
                    try:
                        doc.close()
                    except Exception:
                        pass
                shrink_store()
    return membranes


def _zncc_pair(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float32).ravel()
    fb = b.astype(np.float32).ravel()
    sa = float(fa.std())
    sb = float(fb.std())
    if sa < 1e-4 or sb < 1e-4:
        return 0.0
    return float(np.dot(fa - fa.mean(), fb - fb.mean()) / (len(fa) * sa * sb))


def _background_grain_ncc(
    tmpl: np.ndarray, patch: np.ndarray, *, inverted: bool = False
) -> float:
    """Correlate fine membrane grain OUTSIDE the dark band cores to prove same physical scan."""
    t = tmpl.astype(np.float32)
    p = (255.0 - patch.astype(np.float32)) if inverted else patch.astype(np.float32)
    t_grain = t - cv.GaussianBlur(t, (7, 3), 1.4)
    p_grain = p - cv.GaussianBlur(p, (7, 3), 1.4)
    thresh = float(np.percentile(t, 28))
    mask = t >= thresh
    if int(mask.sum()) < 80:
        return 0.0
    tg = t_grain[mask]
    pg = p_grain[mask]
    if float(tg.std()) < 0.8 or float(pg.std()) < 0.8:
        return 0.0
    return float(np.corrcoef(tg, pg)[0, 1])


def _count_lane_peaks(gray: np.ndarray) -> int:
    """Count distinct horizontal lane/band peaks in a blot strip half."""
    bg = float(np.percentile(gray, 88))
    prof = bg - np.percentile(gray, 15, axis=0)
    if prof.size < 12 or float(prof.max()) < 18.0:
        return 0
    smooth = cv.GaussianBlur(prof.astype(np.float32).reshape(1, -1), (7, 1), 1.5).ravel()
    hi = float(smooth.max())
    if hi < 15.0:
        return 0
    thresh = 0.28 * hi
    peaks = 0
    in_peak = False
    for v in smooth:
        if v >= thresh and not in_peak:
            peaks += 1
            in_peak = True
        elif v < 0.14 * hi:
            in_peak = False
    return peaks


def _highpass_and_grad_ncc(
    tmpl: np.ndarray, patch: np.ndarray, *, inverted: bool = False
) -> tuple[float, float]:
    """Compute high-pass band-detail NCC and Sobel gradient NCC to reject smooth gradients."""
    t = tmpl.astype(np.float32)
    p = (255.0 - patch.astype(np.float32)) if inverted else patch.astype(np.float32)
    sigma = max(2.5, 0.12 * min(t.shape[0], t.shape[1]))
    t_hp = t - cv.GaussianBlur(t, (0, 0), sigma)
    p_hp = p - cv.GaussianBlur(p, (0, 0), sigma)
    hp_ncc = _zncc_pair(t_hp, p_hp)

    tx = cv.Sobel(t, cv.CV_32F, 1, 0, ksize=3)
    ty = cv.Sobel(t, cv.CV_32F, 0, 1, ksize=3)
    px = cv.Sobel(p, cv.CV_32F, 1, 0, ksize=3)
    py = cv.Sobel(p, cv.CV_32F, 0, 1, ksize=3)
    grad_ncc = _zncc_pair(np.concatenate([tx.ravel(), ty.ravel()]), np.concatenate([px.ravel(), py.ravel()]))
    return hp_ncc, grad_ncc


def _best_template_match_scales(
    membrane_f: np.ndarray,
    tmpl_f: np.ndarray,
    scales: list[tuple[float, float]],
    *,
    min_w: int = 24,
    min_h: int = 10,
) -> dict[str, Any]:
    """Search multi-scale TM_CCOEFF_NORMED across positive and negative (inverted) polarity."""
    mh, mw = membrane_f.shape
    th, tw = tmpl_f.shape
    best = {
        "ncc": -1.0,
        "inverted": False,
        "sx": 1.0,
        "sy": 1.0,
        "x": 0,
        "y": 0,
        "w": 0,
        "h": 0,
    }
    for sx, sy in scales:
        nw = int(round(tw * sx))
        nh = int(round(th * sy))
        if nw < min_w or nh < min_h or nw >= mw or nh >= mh:
            continue
        interp = cv.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv.INTER_LINEAR
        rt = cv.resize(tmpl_f, (nw, nh), interpolation=interp)
        if float(rt.std()) < 3.0:
            continue
        res = cv.matchTemplate(membrane_f, rt, cv.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv.minMaxLoc(res)
        if max_val > best["ncc"]:
            best = {
                "ncc": float(max_val),
                "inverted": False,
                "sx": sx,
                "sy": sy,
                "x": int(max_loc[0]),
                "y": int(max_loc[1]),
                "w": nw,
                "h": nh,
            }
        if -min_val > best["ncc"]:
            best = {
                "ncc": float(-min_val),
                "inverted": True,
                "sx": sx,
                "sy": sy,
                "x": int(min_loc[0]),
                "y": int(min_loc[1]),
                "w": nw,
                "h": nh,
            }
    return best


def _scale_grid(
    tw: int,
    th: int,
    mw: int,
    mh: int,
    *,
    step: float = 1.24,
    min_w: int = 24,
    min_h: int = 10,
) -> list[tuple[float, float]]:
    min_s = max(min_w / float(tw), min_h / float(th), 0.14 * mw / float(tw))
    max_s = min((mw - 2) / float(tw), (mh - 2) / float(th), 2.5)
    if min_s > max_s:
        return []
    scales: list[tuple[float, float]] = []
    s = min_s
    while s <= max_s * 1.001:
        scales.append((s, s))
        s *= step
    if not scales or scales[-1][0] < max_s * 0.90:
        scales.append((max_s, max_s))
    return scales


def _has_visible_divider(gray: np.ndarray, split_x: int, window: int = 10) -> bool:
    """Return True if the strip has an intentional white/black (solid or dashed) vertical divider."""
    h, w = gray.shape
    x1 = max(0, split_x - window)
    x2 = min(w, split_x + window + 1)
    band = gray[:, x1:x2]
    if band.size == 0:
        return False
    # Solid or dashed bright-white divider line (e.g. standard journal-mandated white space/line)
    if float((band >= 242).mean(axis=0).max()) >= 0.65:
        # Confirm it actually contrasts with the strip interior (not an all-white background)
        if float(np.median(gray)) < 232.0:
            return True
    # Solid or dashed black divider line
    if float((band <= 15).mean(axis=0).max()) >= 0.65:
        if float(np.median(gray)) > 35.0:
            return True
    return False


def _prepare_membrane_scale(gray: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    h, w = gray.shape
    m = max(h, w)
    if m <= max_dim:
        scale = 1.0
        out = gray
    else:
        scale = max_dim / float(m)
        out = cv.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(out.astype(np.float32), (3, 3), 0.7), scale


def scan_raw_blot_vs_main(
    main_images: Iterable[Path | str | tuple[str, np.ndarray]],
    raw_files: Iterable[Path | str],
    *,
    captions_by_file: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run Rule 3: detect flip/rotation or unsignaled splice mismatches against raw membranes."""
    raw_paths = [Path(p) for p in raw_files if Path(p).is_file()]
    if not raw_paths:
        return []

    membranes = _extract_raw_membranes(raw_paths)
    if not membranes:
        return []

    # Precompute coarse (max 460px) and lazy fine (max 1600px) float32 representations
    coarse_mems = [_prepare_membrane_scale(m["gray"], 460) for m in membranes]
    fine_mems: list[tuple[np.ndarray, float] | None] = [None] * len(membranes)

    def _get_fine(idx: int) -> tuple[np.ndarray, float]:
        if fine_mems[idx] is None:
            fine_mems[idx] = _prepare_membrane_scale(membranes[idx]["gray"], 1600)
        return fine_mems[idx]  # type: ignore[return-value]

    strips: list[dict[str, Any]] = []
    for item in main_images:
        if isinstance(item, tuple):
            fname, arr = item
            bgr, _ = _load_bgr(arr)
        else:
            p = Path(item)
            if MAIN_NON_FIG_RX.search(p.name):
                continue
            bgr, fname = _load_bgr(p)
        if bgr is None:
            continue
        strips.extend(_extract_main_blot_strips(bgr, fname, max_strips=10))

    strips.sort(key=lambda s: s["priority"], reverse=True)
    strips = strips[:16]

    hits: list[dict[str, Any]] = []
    orientations = (
        ("normal", lambda a: a),
        ("flip_h", lambda a: a[:, ::-1]),
        ("flip_v", lambda a: a[::-1, :]),
        ("rot_180", lambda a: a[::-1, ::-1]),
    )

    for strip in strips:
        g_raw = strip["gray"]
        # Inner-trim 2px to avoid outer border frames driving NCC
        g = g_raw[2:-2, 2:-2] if g_raw.shape[0] > 20 and g_raw.shape[1] > 40 else g_raw
        th, tw = g.shape
        if th < 14 or tw < 44:
            continue

        # Check self-symmetry for each non-identity transform
        self_sym = {
            "flip_h": abs(_zncc_pair(g, g[:, ::-1])),
            "flip_v": abs(_zncc_pair(g, g[::-1, :])),
            "rot_180": abs(_zncc_pair(g, g[::-1, ::-1])),
        }
        t_smooth = cv.GaussianBlur(g.astype(np.float32), (3, 3), 0.7)

        # --- Coarse pass 1: check normal orientation first for fast early exit ---
        best_coarse_normal = -1.0
        coarse_scales_by_mem: list[list[tuple[float, float]]] = []
        for midx, (cmem, cscale) in enumerate(coarse_mems):
            scales = _scale_grid(tw, th, cmem.shape[1], cmem.shape[0], step=1.18)
            coarse_scales_by_mem.append(scales)
            if not scales:
                continue
            m_norm = _best_template_match_scales(cmem, t_smooth, scales)
            if m_norm["ncc"] > best_coarse_normal:
                best_coarse_normal = m_norm["ncc"]
            if best_coarse_normal >= 0.90:
                break

        # If unflipped strip already matches a raw membrane cleanly (>= 0.90), skip flips & splices!
        if best_coarse_normal >= 0.90:
            continue

        # --- Coarse pass 2: check flip/rot orientations only if normal < 0.72 ---
        best_coarse_trans: dict[str, Any] | None = None
        if best_coarse_normal < 0.72:
            for midx, (cmem, cscale) in enumerate(coarse_mems):
                scales = coarse_scales_by_mem[midx]
                if not scales:
                    continue
                for oname, fn in orientations[1:]:
                    if self_sym[oname] >= 0.68:
                        continue
                    m_tr = _best_template_match_scales(cmem, fn(t_smooth), scales)
                    if best_coarse_trans is None or m_tr["ncc"] > best_coarse_trans["ncc"]:
                        best_coarse_trans = dict(m_tr, orientation=oname, midx=midx, cscale=cscale)

        # --- Fine verification pass for orientation flip ---
        flagged_flip = False
        if (
            best_coarse_trans is not None
            and best_coarse_trans["ncc"] >= 0.70
            and best_coarse_normal < 0.72
        ):
            oname = best_coarse_trans["orientation"]
            midx = best_coarse_trans["midx"]
            fmem, fscale = _get_fine(midx)
            scale_ratio = fscale / best_coarse_trans["cscale"]
            s0 = best_coarse_trans["sx"] * scale_ratio
            fine_scales = [
                (s0 * fx, s0 * fy)
                for fx in (0.88, 0.92, 0.96, 0.99, 1.0, 1.02, 1.05, 1.09, 1.13)
                for fy in (0.91, 0.96, 1.0, 1.04, 1.09)
            ]
            trans_fn = dict(orientations)[oname]
            t_trans = trans_fn(t_smooth)
            fine_tr = _best_template_match_scales(fmem, t_trans, fine_scales)

            if fine_tr["ncc"] >= 0.88:
                # Re-verify best normal match at fine scale across ALL membranes
                best_fine_normal = best_coarse_normal
                best_fine_normal_info: tuple[int, dict[str, Any]] | None = None
                for nidx in range(len(membranes)):
                    nfmem, _ = _get_fine(nidx)
                    nscales = _scale_grid(tw, th, nfmem.shape[1], nfmem.shape[0], step=1.12)
                    if not nscales:
                        continue
                    fnorm = _best_template_match_scales(nfmem, t_smooth, nscales)
                    if fnorm["ncc"] >= best_fine_normal:
                        best_fine_normal = fnorm["ncc"]
                        best_fine_normal_info = (nidx, fnorm)

                # High-pass & Sobel gradient verification on exact matched patch
                x, y, pw, ph = fine_tr["x"], fine_tr["y"], fine_tr["w"], fine_tr["h"]
                patch = fmem[y : y + ph, x : x + pw]
                t_resized = cv.resize(
                    trans_fn(g).astype(np.float32),
                    (pw, ph),
                    interpolation=cv.INTER_AREA if pw < tw else cv.INTER_LINEAR,
                )
                hp_ncc, grad_ncc = _highpass_and_grad_ncc(
                    t_resized, patch, inverted=fine_tr["inverted"]
                )

                # Also compute gradient NCC of the best normal match to distinguish shared vertical
                # band-height profile (~0.55-0.65 raw NCC) from genuine unflipped band match.
                norm_grad_ncc = 0.0
                if best_fine_normal_info is not None:
                    nidx, fnorm = best_fine_normal_info
                    if fnorm["w"] > 0 and fnorm["h"] > 0:
                        nfmem, _ = _get_fine(nidx)
                        npatch = nfmem[
                            fnorm["y"] : fnorm["y"] + fnorm["h"],
                            fnorm["x"] : fnorm["x"] + fnorm["w"],
                        ]
                        tn_r = cv.resize(
                            g.astype(np.float32),
                            (fnorm["w"], fnorm["h"]),
                            interpolation=cv.INTER_AREA if fnorm["w"] < tw else cv.INTER_LINEAR,
                        )
                        _, norm_grad_ncc = _highpass_and_grad_ncc(
                            tn_r, npatch, inverted=fnorm["inverted"]
                        )

                passes_normal_margin = (best_fine_normal < 0.55) or (
                    fine_tr["ncc"] >= 0.94
                    and best_fine_normal < 0.68
                    and (fine_tr["ncc"] - best_fine_normal) >= 0.30
                    and hp_ncc >= 0.85
                    and grad_ncc >= 0.78
                    and norm_grad_ncc < 0.40
                )

                if passes_normal_margin and hp_ncc >= 0.72 and grad_ncc >= 0.62:
                    mem = membranes[midx]
                    flagged_flip = True
                    hits.append(
                        {
                            "rule": "raw_blot_vs_main_mismatch",
                            "module": MODULE,
                            "tier": "high",
                            "score": round(min(0.99, 0.88 + 0.10 * (fine_tr["ncc"] - 0.88) / 0.12), 3),
                            "file": strip["file"],
                            "summary": (
                                f"Main-figure blot strip matches raw membrane ({mem['file']} p.{mem['page']}) "
                                f"only after {oname} (NCC={fine_tr['ncc']:.3f}, HP={hp_ncc:.3f}, "
                                f"normal_best={best_fine_normal:.3f})"
                            ),
                            "evidence": {
                                "subtype": f"orientation_{oname}",
                                "main_file": strip["file"],
                                "main_box": strip["box"],
                                "raw_file": mem["file"],
                                "raw_page": mem["page"],
                                "raw_match_box": [
                                    int(round(x / fscale)),
                                    int(round(y / fscale)),
                                    int(round(pw / fscale)),
                                    int(round(ph / fscale)),
                                ],
                                "orientation": oname,
                                "polarity_inverted": bool(fine_tr["inverted"]),
                                "transformed_ncc": round(fine_tr["ncc"], 4),
                                "highpass_ncc": round(hp_ncc, 4),
                                "gradient_ncc": round(grad_ncc, 4),
                                "best_normal_ncc": round(best_fine_normal, 4),
                                "best_normal_gradient_ncc": round(norm_grad_ncc, 4),
                                "self_symmetry": round(self_sym[oname], 4),
                            },
                        }
                    )

        # --- Unsignaled non-adjacent lane splice check ---
        if not flagged_flip and best_coarse_normal < 0.86 and tw >= 110 and th >= 20:
            mid = tw // 2
            if not _has_visible_divider(g, mid, window=10):
                left_g = g[:, : mid - 2]
                right_g = g[:, mid + 2 :]
                left_t = t_smooth[:, : mid - 2]
                right_t = t_smooth[:, mid + 2 :]
                min_w_lr = min(left_g.shape[1], right_g.shape[1])
                halves_self_sim = abs(_zncc_pair(left_g[:, :min_w_lr], right_g[:, :min_w_lr]))
                if (
                    float(left_t.std()) >= 10.0
                    and float(right_t.std()) >= 10.0
                    and halves_self_sim < 0.82
                    and _count_lane_peaks(left_g) >= 2
                    and _count_lane_peaks(right_g) >= 2
                ):
                    lw, lh = left_t.shape[1], left_t.shape[0]
                    for midx, (cmem, cscale) in enumerate(coarse_mems):
                        lscales = _scale_grid(lw, lh, cmem.shape[1], cmem.shape[0], step=1.24, min_w=24, min_h=12)
                        if not lscales:
                            continue
                        ml = _best_template_match_scales(cmem, left_t, lscales, min_w=24, min_h=12)
                        if ml["ncc"] < 0.88:
                            continue
                        # Constrain right half to compatible scale on the SAME membrane
                        s_ref = ml["sx"]
                        rscales = [(s_ref * k, s_ref * k) for k in (0.94, 0.98, 1.0, 1.02, 1.06)]
                        mr = _best_template_match_scales(cmem, right_t, rscales, min_w=24, min_h=12)
                        if mr["ncc"] < 0.88 or mr["inverted"] != ml["inverted"]:
                            continue
                        # Same horizontal row on membrane?
                        if abs(mr["y"] - ml["y"]) > max(6, int(round(0.16 * ml["h"]))):
                            continue
                        inter_x = max(0, min(ml["x"] + ml["w"], mr["x"] + mr["w"]) - max(ml["x"], mr["x"]))
                        if inter_x > 0.15 * min(ml["w"], mr["w"]):
                            continue
                        gap = mr["x"] - (ml["x"] + ml["w"])
                        reordered = mr["x"] + mr["w"] <= ml["x"]
                        excised = gap >= max(14, int(round(0.30 * ml["w"])))
                        if not (excised or reordered):
                            continue

                        # Fine verification on full-res membrane
                        fmem, fscale = _get_fine(midx)
                        sr = fscale / cscale
                        fs = [(s_ref * sr * fx, s_ref * sr * fy) for fx in (0.95, 0.98, 1.0, 1.02, 1.05) for fy in (0.96, 1.0, 1.04)]
                        fl = _best_template_match_scales(fmem, left_t, fs)
                        fr = _best_template_match_scales(fmem, right_t, fs)
                        if fl["ncc"] < 0.945 or fr["ncc"] < 0.945 or fl["inverted"] != fr["inverted"]:
                            continue
                        if abs(fr["y"] - fl["y"]) > max(8, int(round(0.16 * fl["h"]))):
                            continue
                        finter_x = max(0, min(fl["x"] + fl["w"], fr["x"] + fr["w"]) - max(fl["x"], fr["x"]))
                        if finter_x > 0.15 * min(fl["w"], fr["w"]):
                            continue
                        fgap = fr["x"] - (fl["x"] + fl["w"])
                        freordered = fr["x"] + fr["w"] <= fl["x"]
                        fexcised = fgap >= max(18, int(round(0.30 * fl["w"])))
                        if not (fexcised or freordered):
                            continue

                        pl = fmem[fl["y"] : fl["y"] + fl["h"], fl["x"] : fl["x"] + fl["w"]]
                        pr = fmem[fr["y"] : fr["y"] + fr["h"], fr["x"] : fr["x"] + fr["w"]]
                        tl_r = cv.resize(left_g.astype(np.float32), (fl["w"], fl["h"]))
                        tr_r = cv.resize(right_g.astype(np.float32), (fr["w"], fr["h"]))
                        hpl, grl = _highpass_and_grad_ncc(tl_r, pl, inverted=fl["inverted"])
                        hpr, grr = _highpass_and_grad_ncc(tr_r, pr, inverted=fr["inverted"])
                        if min(hpl, hpr) < 0.82 or min(grl, grr) < 0.72:
                            continue

                        bgl = _background_grain_ncc(tl_r, pl, inverted=fl["inverted"])
                        bgr_ncc = _background_grain_ncc(tr_r, pr, inverted=fr["inverted"])
                        if min(bgl, bgr_ncc) < 0.45:
                            continue

                        # Confirm continuous strip does NOT match as well as the two split halves
                        f_whole = _best_template_match_scales(fmem, t_smooth, fs)
                        whole_hp = 0.0
                        if f_whole["w"] > 0 and f_whole["h"] > 0:
                            pw_patch = fmem[
                                f_whole["y"] : f_whole["y"] + f_whole["h"],
                                f_whole["x"] : f_whole["x"] + f_whole["w"],
                            ]
                            tw_r = cv.resize(g.astype(np.float32), (f_whole["w"], f_whole["h"]))
                            whole_hp, _ = _highpass_and_grad_ncc(
                                tw_r, pw_patch, inverted=f_whole["inverted"]
                            )
                        if f_whole["ncc"] >= min(fl["ncc"], fr["ncc"]) - 0.12:
                            continue

                        mem = membranes[midx]
                        splice_kind = "unsignaled_reordered_splice" if freordered else "unsignaled_excised_lanes_splice"
                        hits.append(
                            {
                                "rule": "raw_blot_vs_main_mismatch",
                                "module": MODULE,
                                "tier": "high",
                                "score": round(min(0.97, 0.88 + 0.08 * (min(fl["ncc"], fr["ncc"]) - 0.90) / 0.10), 3),
                                "file": strip["file"],
                                "summary": (
                                    f"Main-figure blot strip splices non-adjacent regions of {mem['file']} p.{mem['page']} "
                                    f"({splice_kind}, left_NCC={fl['ncc']:.3f}, right_NCC={fr['ncc']:.3f}, "
                                    f"whole_NCC={f_whole['ncc']:.3f}) without a visible divider"
                                ),
                                "evidence": {
                                    "subtype": splice_kind,
                                    "main_file": strip["file"],
                                    "main_box": strip["box"],
                                    "raw_file": mem["file"],
                                    "raw_page": mem["page"],
                                    "left_ncc": round(fl["ncc"], 4),
                                    "right_ncc": round(fr["ncc"], 4),
                                    "left_highpass_ncc": round(hpl, 4),
                                    "right_highpass_ncc": round(hpr, 4),
                                    "left_bg_grain_ncc": round(bgl, 4),
                                    "right_bg_grain_ncc": round(bgr_ncc, 4),
                                    "whole_strip_ncc": round(f_whole["ncc"], 4),
                                    "whole_highpass_ncc": round(whole_hp, 4),
                                    "raw_left_box": [
                                        int(round(fl["x"] / fscale)),
                                        int(round(fl["y"] / fscale)),
                                        int(round(fl["w"] / fscale)),
                                        int(round(fl["h"] / fscale)),
                                    ],
                                    "raw_right_box": [
                                        int(round(fr["x"] / fscale)),
                                        int(round(fr["y"] / fscale)),
                                        int(round(fr["w"] / fscale)),
                                        int(round(fr["h"] / fscale)),
                                    ],
                                    "raw_gap_px": int(round(fgap / fscale)),
                                    "polarity_inverted": bool(fl["inverted"]),
                                },
                            }
                        )
                        break

    return hits


# ---------------------------------------------------------------------------
# Unified paper-level entrypoint
# ---------------------------------------------------------------------------


def _classify_paper_files(
    paths: list[Path], supp_caps: dict[str, str]
) -> tuple[list[Path], list[Path]]:
    """Split paper files into (main_figure_images, raw_blot_supplement_files)."""
    main_imgs: list[Path] = []
    raw_supps: list[Path] = []
    for p in paths:
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        name = p.name
        name_l = name.lower()
        cap = _lookup_caption(p, supp_caps)

        if ext == ".pdf":
            # Skip main article PDF (e.g. PMC12345678.1.pdf)
            if re.fullmatch(r"(?:\d+-)?pmc\d+(?:\.\d+)?\.pdf", name_l):
                continue
            if NON_BLOT_SUPP_RX.search(name) or NON_BLOT_SUPP_RX.search(cap):
                continue
            if (
                RAW_BLOT_NAME_RX.search(name)
                or RAW_BLOT_NAME_RX.search(cap)
                or SUPP_FILE_NAME_RX.search(name)
                or BLOT_TEXT_RX.search(cap)
            ):
                raw_supps.append(p)
        elif ext in IMAGE_EXTS:
            if NON_BLOT_SUPP_RX.search(name) or NON_BLOT_SUPP_RX.search(cap):
                continue
            if RAW_BLOT_NAME_RX.search(name) or RAW_BLOT_NAME_RX.search(cap):
                raw_supps.append(p)
            elif not MAIN_NON_FIG_RX.search(name):
                main_imgs.append(p)
    return main_imgs, raw_supps


def scan_paper(
    files: Iterable[Path | str],
    *,
    xml: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run all three v14 non-duplication visual forensic detectors on a paper's files."""
    paths = [Path(f) for f in files if Path(f).is_file()]
    if not paths:
        return []

    xml_summary, fig_caps, supp_caps = _load_xml_context(paths, xml)
    all_caps = {**supp_caps, **fig_caps}

    hits: list[dict[str, Any]] = []

    # Rule 1: AI generation / Generative Fill & Microscopy acquisition metadata
    hits.extend(
        scan_metadata_provenance(
            paths,
            xml_text=xml_summary,
            captions_by_file=all_caps,
        )
    )

    main_imgs, raw_supps = _classify_paper_files(paths, supp_caps)

    # Rule 2: Inpainting / erasure noise dead-zones on main figures (and lossless PDF bitmaps if needed)
    for img_path in main_imgs:
        hits.extend(scan_inpainting_deadzone(img_path))

    # Rule 3: Raw uncropped blot vs main-figure orientation & splice verification
    if main_imgs and raw_supps:
        hits.extend(
            scan_raw_blot_vs_main(
                main_imgs,
                raw_supps,
                captions_by_file=all_caps,
            )
        )

    return hits
