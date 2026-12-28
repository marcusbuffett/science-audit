import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import multiprocessing
import re
import signal
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
import pandas as pd
import pymupdf as fitz
import requests
from scipy.spatial import cKDTree

AUDIT = Path("/tmp/wave2c_genomics_audit.json")
HITS = Path("/tmp/wave2c_genomics_hits.json")
BENCH = Path(__file__).resolve().parents[1] / "data_tmp/shadow_bench_500/papers"
FIGURE = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/f94b/10066924/85198fe9c338/nihms-1883502-f0003.jpg"
QUERIES = {
    "2444": '"10x" AND "single cell" AND "Homo sapiens"[organism] AND MTX[suppFile] AND gse[ETYP]',
    "778": "FPKM AND (counts OR count) AND gse[ETYP]",
}
session = requests.Session()
last = 0
downloaded = 0


def fetch(url, limit=8_000_000, **params):
    global last, downloaded
    for attempt in range(3):
        time.sleep(max(0, last + 0.42 - time.monotonic()))
        last = time.monotonic()
        try:
            with session.get(url, params=params, stream=True, timeout=(8, 40)) as r:
                r.raise_for_status()
                if int(r.headers.get("Content-Length", 0)) > limit:
                    raise ValueError("size limit")
                buf = io.BytesIO()
                for chunk in r.iter_content(262144):
                    downloaded += len(chunk)
                    if (
                        buf.tell() + len(chunk) > limit
                        or downloaded > 1_500_000_000
                        or time.monotonic() - last > 120
                    ):
                        raise ValueError("download budget")
                    buf.write(chunk)
                return buf.getvalue()
        except requests.RequestException as e:
            if attempt == 2 or (
                e.response is not None and e.response.status_code in (403, 404)
            ):
                raise
            time.sleep(3 * (attempt + 1))


def unpack(raw, limit=80_000_000):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as z:
        data = z.read(limit + 1)
        if len(data) > limit:
            raise ValueError("expanded size limit")
        return data


def base(gse):
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/"


def triplets(gse):
    listing = fetch(base(gse) + "suppl/filelist.txt").decode().splitlines()
    if not any(line.startswith("Archive\t" + gse + "_RAW.tar\t") for line in listing):
        return {}
    groups = defaultdict(dict)
    for line in listing:
        fields = line.split("\t")
        if len(fields) < 4 or fields[0] != "File":
            continue
        name = fields[1]
        m = re.fullmatch(
            r"(GSM\d+.*?)(matrix\.mtx|features\.tsv|barcodes\.tsv)\.gz",
            name,
            re.IGNORECASE,
        )
        if m:
            groups[m[1]][m[2].lower().split(".")[0]] = [name, int(fields[3])]
    return {k: v for k, v in groups.items() if len(v) == 3}


def files(gse):
    html = fetch(base(gse) + "suppl/").decode()
    return [
        name
        for name in re.findall(r'href="([^"/]+)"', html)
        if re.search(r"\.(?:csv|txt|tab|tsv)(?:\.gz)?$", name, re.IGNORECASE)
    ]


def discover(report, rule):
    ids = json.loads(
        fetch(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            db="gds",
            term=QUERIES[rule],
            retmode="json",
            retmax=560,
        )
    )["esearchresult"]["idlist"]
    pool = report.setdefault("candidates", {}).setdefault(rule, {})
    checked = report.setdefault("discovery", {}).setdefault(rule, {})
    for uid in ids:
        if len(pool) >= (65 if rule == "2444" else 95):
            break
        gse = f"GSE{int(uid) - 200000000}"
        if gse in checked or gse in {"GSE168809", "GSE178175"}:
            continue
        try:
            if rule == "2444":
                groups = triplets(gse)
                if len({re.match(r"GSM\d+", k)[0] for k in groups}) >= 2:
                    pool[gse] = groups
                checked[gse] = len(groups)
            else:
                names = files(gse)
                if any("fpkm" in n.lower() for n in names) and any(
                    "count" in n.lower() for n in names
                ):
                    pool[gse] = names
                checked[gse] = len(names)
        except (requests.RequestException, ValueError) as exc:
            checked[gse] = str(exc)
        if len(checked) % 25 == 0:
            print(rule, len(checked), len(pool), downloaded, flush=True)
            AUDIT.write_text(json.dumps(report))
    AUDIT.write_text(json.dumps(report))


def strips(image):
    b, g, r = cv2.split(image)
    green = cv2.threshold(cv2.subtract(g, cv2.max(r, b)), 14, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(
        cv2.dilate(green, np.ones((3, 5), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        x = left + 4
        w = width - 8
        if (
            w < 80
            or not 5 <= height <= w
            or cv2.contourArea(contour) > width * height * 0.55
        ):
            continue
        y = top + height
        roi = image[y : y + int(w * 0.35), x : x + w]
        if len(roi) < 8:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(float)
        edges = np.abs(np.diff(gray, axis=1)).mean(1)
        stable = (
            (np.abs(np.diff(gray, axis=0)).mean(1) < 10)
            & (edges[:-1] > 16)
            & (edges[1:] > 16)
        )
        for start, end in np.flatnonzero(np.diff(np.r_[False, stable, False])).reshape(
            -1, 2
        ):
            start, end = int(start), int(end) + 1
            if end - start < 6 or start > w * 0.12 or end - start > w * 0.26:
                continue
            key = roi[end : end + max(5, w // 12)].astype(float)
            if not len(key):
                continue
            colors = key[:, :, 2] - key[:, :, 0]
            if not (
                (colors[:, : w // 3].mean(1) > 30)
                & (colors[:, -w // 3 :].mean(1) < -30)
            ).any():
                continue
            pad = (end - start) // 6
            band = gray[start + pad : end - pad]
            if np.mean(np.ptp(roi[start + pad : end - pad], axis=2)) > 18:
                continue
            trace = 255 - band.mean(0)
            if np.count_nonzero(np.abs(np.diff(trace)) > 30) < 12:
                continue
            panel = cv2.resize(image[top : y + end, x : x + w], (96, 64))
            yield (x, y + start + pad, w, len(band)), trace, panel
            break


def unit(arr):
    arr = arr - arr.mean()
    return arr / max(1e-12, np.linalg.norm(arr))


def alignments(a, b):
    w = min(len(a), len(b))
    grid = np.arange(w)
    for step in range(-int(w * 0.1), int(w * 0.1) + 1):
        shift = step / 2
        points = grid[(grid + shift >= 0) & (grid + shift <= len(a) - 1)]
        if len(points) < 80:
            continue
        u = np.interp(points + shift, np.arange(len(a)), a)
        v = b[points]
        r = float(unit(u) @ unit(v))
        d = float(unit(np.diff(u)) @ unit(np.diff(v)))
        yield r, d, shift, u, v


def circular_peak(u, v):
    u, v = unit(np.diff(u)), unit(np.diff(v))
    scores = np.fft.irfft(np.fft.rfft(u) * np.fft.rfft(v).conj(), n=len(u))
    return float(scores[3:-2].max())


def concordance(bands):
    matches = []
    for left, right in itertools.combinations(
        sorted(range(len(bands)), key=lambda i: bands[i][0]), 2
    ):
        (x, y, w, h), a, p = bands[left]
        (xx, yy, ww, hh), b, q = bands[right]
        if xx - x < w * 0.9 or abs(yy - y) > w * 0.2 or abs(w - ww) > 0.05 * w:
            continue
        r, d, shift, u, v = max(
            alignments(a, b), key=lambda t: min(t[0] - 0.8, t[1] - 0.6)
        )
        if r < 0.80 or d < 0.60 or r > 0.995 or cv2.absdiff(p, q).mean() < 2:
            continue
        other = circular_peak(u, v)
        if d - other >= 0.25:
            matches.append(
                {
                    "indices": [left, right],
                    "boxes": [[x, y, w, h], [xx, yy, ww, hh]],
                    "shift": shift,
                    "pearson": r,
                    "difference": d,
                    "other_shift": other,
                }
            )
    for m, n in itertools.combinations(matches, 2):
        a, b = m["indices"]
        c, d = n["indices"]
        if len({a, b, c, d}) != 4 or abs(m["shift"] - n["shift"]) > 2:
            continue
        if any(
            abs(bands[i][0][0] - bands[j][0][0]) > bands[i][0][2] * 0.1
            for i, j in [(a, c), (b, d)]
        ):
            continue
        if abs(bands[a][0][1] - bands[c][0][1]) < 0.25 * bands[a][0][2]:
            continue
        mismatch = max(
            score[1]
            for i, j in [(a, d), (c, b), (a, c), (b, d)]
            for score in alignments(bands[i][1], bands[j][1])
        )
        if min(m["difference"], n["difference"]) - mismatch >= 0.25:
            yield {"pairs": [m, n], "mismatch": mismatch}


def scan_image(image):
    bands = list(strips(image))
    return {"bands": [row[0] for row in bands], "hits": list(concordance(bands))}


def origin_image():
    raw = fetch(FIGURE)
    return dict(
        url=FIGURE,
        sha256=hashlib.sha256(raw).hexdigest(),
        **scan_image(cv2.imdecode(np.frombuffer(raw, np.uint8), 1)),
    )


def sample_info(section):
    def field(pattern):
        match = re.search(pattern, section, re.IGNORECASE | re.MULTILINE)
        return match[1].strip().casefold() if match else None

    return {
        "biosample": field(r"BioSample: .*?/(SAM[NED]\w+)\s*$"),
        "donor": field(
            r"^!Sample_characteristics_ch1 = (?:donor|patient|individual|subject)(?:[ _-]?id)?:\s*([\w.-]+)\s*$"
        ),
        "age": field(
            r"^!Sample_characteristics_ch1 = age(?: \(years\))?: (\d+)(?: years?(?: old)?)?\s*$"
        ),
        "title": field(r"^!Sample_title = (.+)$"),
    }


def conflict(a, b):
    def differs(key):
        return a[key] and b[key] and a[key] != b[key]

    return differs("biosample") and (differs("donor") or differs("age"))


def verify_triplet(urls, sizes):
    digests = {}
    dimensions = {}
    for kind in ("barcodes", "features", "matrix"):
        u, v = urls[kind]
        data = fetch(u, 160_000_000)
        other = fetch(v, 160_000_000)
        if [len(data), len(other)] != sizes[kind]:
            raise ValueError("archive size mismatch")
        raw = unpack(data, 900_000_000)
        if data != other and raw != unpack(other, 900_000_000):
            return {"excluded": kind + " differs"}
        digests[kind] = hashlib.sha256(raw).hexdigest()
        if kind != "matrix":
            dimensions[kind] = len(raw.splitlines())
            if kind == "barcodes" and dimensions[kind] < 100:
                return {"excluded": "few barcodes"}
            continue
        stream = io.BytesIO(raw)
        if (
            not stream.readline()
            .lower()
            .startswith(b"%%matrixmarket matrix coordinate integer general")
        ):
            return {"excluded": "not integer coordinates"}
        header = stream.readline()
        while header.startswith(b"%"):
            header = stream.readline()
        genes, cells, entries = map(int, header.split())
        if (genes, cells) != (dimensions["features"], dimensions["barcodes"]):
            raise ValueError("inconsistent dimensions")
        offset = stream.tell()
        if raw.count(b"\n", offset) + int(not raw.endswith(b"\n")) != entries:
            raise ValueError("inconsistent entry count")
        nonzero = 0
        for line in stream:
            i, j, value = map(int, line.split())
            if not (1 <= i <= genes and 1 <= j <= cells and value >= 0):
                raise ValueError("invalid matrix entry")
            nonzero += value > 0
            if nonzero >= 10000:
                break
        if nonzero < 10000:
            return {"excluded": "few counts"}
        digests["coordinates"] = hashlib.sha256(memoryview(raw)[offset:]).hexdigest()
        return {
            "sha256": digests,
            "dimensions": dimensions,
            "entries": entries,
            "urls": urls,
        }


def donor_scan(gse, groups):
    by_size = defaultdict(list)
    for label, fileset in groups.items():
        by_size[fileset["matrix"][1]].append(label)
    pairs = [
        pair
        for group in by_size.values()
        for pair in itertools.combinations(group, 2)
        if re.match(r"GSM\d+", pair[0])[0] != re.match(r"GSM\d+", pair[1])[0]
    ]
    result = {
        "triplets": len(groups),
        "collisions": len(pairs),
        "review": [],
        "hits": [],
    }
    if not pairs:
        return result
    if len(pairs) > 50:
        raise ValueError("collision budget")
    text = unpack(fetch(base(gse) + f"soft/{gse}_family.soft.gz")).decode()
    series = "\n".join(
        line for line in text.splitlines() if line.startswith("!Series_")
    )
    samples = {k: v for k, v in re.findall(r"\^SAMPLE = (GSM\d+)\n([^\^]+)", text)}
    for pair in pairs:
        ids = [re.match(r"GSM\d+", k)[0] for k in pair]
        sections = [samples[k] for k in ids]
        donors = list(map(sample_info, sections))
        record = {"samples": ids, "donors": donors}
        result["review"].append(record)
        combined = "\n".join([series, *sections])
        if re.search(
            r"\b(?:pool(?:ed|ing)?|multiplexed|demultiplex\w*|technical replicate\w*|re-?run\w*|aliase?s?|(?:joint|merged|combined|shared) (?:count |expression )?(?:matri\w+|librar\w+))\b",
            combined,
            re.IGNORECASE,
        ):
            record["excluded"] = "pooling, joint analysis or reruns"
            continue
        if not conflict(*donors):
            record["excluded"] = "no explicit donor conflict"
            continue
        if not re.search(r"10[xX]|cell ?ranger|chromium", combined, re.IGNORECASE):
            record["excluded"] = "no 10x assay"
            continue
        urls = defaultdict(list)
        sizes = defaultdict(list)
        for k, gsm, section in zip(pair, ids, sections):
            for kind, (name, size) in groups[k].items():
                url = (
                    f"ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
                )
                if not re.search(
                    r"^!Sample_supplementary_file\w* = (?:ftp|https)://"
                    + re.escape(url)
                    + r"$",
                    section,
                    re.MULTILINE,
                ):
                    raise ValueError("SOFT/manifest disagreement")
                if text.count(url) != 1:
                    record["excluded"] = "shared URL"
                sizes[kind].append(size)
                urls[kind].append("https://" + url)
        if "excluded" in record:
            continue
        verified = verify_triplet(urls, sizes)
        if "excluded" in verified:
            record.update(verified)
        else:
            result["hits"].append({**record, **verified})
    return result


def timeout(signum, frame):
    raise TimeoutError("paper budget")


def paper(path):
    cv2.setNumThreads(1)
    signal.signal(signal.SIGALRM, timeout)
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 3.65)
    out = {"jpeg": 0, "pages": 0, "bands": {}, "hits": [], "errors": []}

    def inspect(name, image):
        scan = scan_image(image)
        if scan["bands"]:
            out["bands"][name] = scan["bands"]
        for hit in scan["hits"]:
            out["hits"].append(dict(source=name, **hit))

    try:
        for p in sorted(path.glob("*.jpg")):
            image = cv2.imread(str(p))
            if image is None:
                out["errors"].append(p.name)
                continue
            inspect(p.name, image)
            out["jpeg"] += 1
        xml = next(path.glob("*.xml"))
        if re.search(rb"\bGSEA\b|gene.set enrichment", xml.read_bytes(), re.IGNORECASE):
            for p in sorted(
                path.glob("*.pdf"), key=lambda f: not f.name.startswith(path.name)
            ):
                with fitz.open(p) as doc:
                    for page in doc:
                        if time.monotonic() - start > 3.2:
                            out["errors"].append("PDF budget")
                            return path.name, out
                        if not re.search(
                            r"GSEA|enrichment|hallmark|ranked list",
                            page.get_text(),
                            re.IGNORECASE,
                        ):
                            continue
                        pix = page.get_pixmap(
                            matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB, alpha=False
                        )
                        image = np.frombuffer(pix.samples_mv, np.uint8).reshape(
                            pix.height, pix.width, 3
                        )
                        inspect(
                            f"{p.name} p{page.number + 1}",
                            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                        )
                        out["pages"] += 1
    except (TimeoutError, ValueError, RuntimeError, cv2.error, OSError) as e:
        out["errors"].append(str(e))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out["seconds"] = round(time.monotonic() - start, 3)
    return path.name, out


def image_sweep():
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        return dict(
            workers.map(paper, sorted(p for p in BENCH.iterdir() if p.is_dir()))
        )


def cyclic(counts, fpkm):
    if (
        counts.shape != fpkm.shape
        or counts.shape[1] < 3
        or np.any(counts < 0)
        or not np.isfinite(counts + fpkm).all()
    ):
        raise ValueError("invalid count and FPKM blocks")
    valid = (counts > 0).all(1) & ((fpkm > 0).all(1) | (fpkm < 0).all(1))
    n = int(valid.sum())
    neg = (fpkm < 0) & (counts > 0)
    ratios = Counter((fpkm[neg] / counts[neg]).round(5).tolist())
    out = {
        "rows": len(counts),
        "eligible": n,
        "samples": counts.shape[1],
        "negative_cells": int((fpkm < 0).sum()),
        "negative_rows": int((fpkm < 0).any(1).sum()),
        "distinct_negative_ratios": len(ratios),
        "negative_ratios": ratios.most_common(10),
        "hits": [],
    }
    if n < 200:
        out["excluded"] = "few complete rows"
        return out
    values = np.abs(fpkm[valid])
    if np.allclose(values, np.round(values, 3), atol=1e-10, rtol=0):
        out["excluded"] = "coarsely rounded FPKM"
        return out
    vectors = np.log(values) - np.log(counts[valid])
    vectors -= vectors.mean(1, keepdims=True)
    if np.count_nonzero(np.ptp(vectors, axis=1) >= 0.0098) < 0.95 * n:
        return out
    ordered = np.sort(vectors, axis=1)
    middle = np.median(ordered, axis=0)
    if (np.max(abs(ordered - middle), axis=1) <= 2e-4).sum() < 0.95 * n:
        return out
    tree = cKDTree(vectors)
    remaining = np.ones(n, dtype=bool)
    for _ in range(12):
        if remaining.sum() < n * 0.1:
            break
        available = np.flatnonzero(remaining)
        sample = vectors[
            available[
                np.linspace(0, len(available) - 1, min(len(available), 256), dtype=int)
            ]
        ]
        seed = sample[
            np.argmax(tree.query_ball_point(sample, 2e-4, p=np.inf, return_length=True))
        ]
        neighborhood = tree.query_ball_point(seed, 2e-4, p=np.inf)
        remaining[neighborhood] = False
        center = np.median(vectors[neighborhood], axis=0)
        rotations = []
        shifts = {}
        for i in range(len(center)):
            rolled = np.roll(center, i)
            if any(np.max(abs(rolled - prev)) < 0.01 for prev in rotations):
                continue
            size = tree.query_ball_point(rolled, 1e-4, p=np.inf, return_length=True)
            if size:
                rotations.append(rolled)
                shifts[i] = int(size)
        covered = sum(shifts.values())
        if (
            covered >= max(200, 0.95 * n)
            and sum(s >= n * 0.1 for s in shifts.values()) >= 3
        ):
            out["hits"].append(
                {
                    "log_vector": center.tolist(),
                    "shifts": shifts,
                    "covered": covered,
                    "share": covered / n,
                }
            )
            break
    return out


def origin_fpkm():
    gse = "GSE168809"
    metadata = unpack(fetch(base(gse) + f"matrix/{gse}_series_matrix.txt.gz")).decode()
    if (
        "35075279" not in metadata
        or "readcounts (column J-M) and FPKM values (column N-Q)" not in metadata
    ):
        raise ValueError("origin annotation changed")
    url = base(gse) + "suppl/GSE168809_WTvsKO.csv.gz"
    raw = unpack(fetch(url))
    header = next(csv.reader(io.StringIO(raw.decode())))
    if header[9:13] != header[13:17] or len(set(header[9:13])) != 4:
        raise ValueError("unmatched samples")
    blocks = np.loadtxt(
        io.BytesIO(raw), delimiter=",", skiprows=1, usecols=range(9, 17)
    )
    return dict(
        url=url,
        sha256=hashlib.sha256(raw).hexdigest(),
        **cyclic(blocks[:, :4], blocks[:, 4:]),
    )


EXCLUDE = r"log(?:2|10)?[(_ .-]*(?:transformed|fpkm|count)|(?:fpkm|count)s?[_ .-]*log|centered|imput|residual|rounded|z[_ .-]?score|normalized[_ .-]*counts?"
ANNOTATION = r"(?:gene[_. -]?(?:id|name|symbol|type|biotype|length|start|end|chr|strand|description)|symbol|length|chr|chromosome|start|end|strand|description|biotype|tf_family|entrezid|transcript_id|go|kegg|ko_entry|ec|trans_type|do|reactome|tf|tfamily|tf family|family|gene_Dbxref|coding_type|(?:go|reactome|wiki)_(?:id|term)|pathway(?:_description)?)"
COUNT = r"(?:(?:raw|expected|read)[ ._-]*)?counts?"
FPKM = r"fpkm"


def pair_files(names):
    def key(name):
        return re.sub(
            r"[^a-z0-9]", "", re.sub(COUNT + "|" + FPKM, "", unquote(name).lower())
        )

    count = [
        n
        for n in names
        if re.search(COUNT, n, re.IGNORECASE)
        and not re.search(EXCLUDE, n, re.IGNORECASE)
    ]
    expr = [
        n
        for n in names
        if re.search(FPKM, n, re.IGNORECASE)
        and not re.search(EXCLUDE, n, re.IGNORECASE)
    ]
    for c, f in itertools.product(count, expr):
        if key(c) == key(f) or len(count) == len(expr) == 1:
            return c, f
    raise ValueError("ambiguous file pair")


def table(url):
    data = fetch(url, 20_000_000)
    if url.endswith(".gz"):
        data = unpack(data, 120_000_000)
    first = data.split(b"\n", 1)[0].decode("utf-8-sig")
    sep = "\t" if "\t" in first else ","
    header = next(csv.reader([first], delimiter=sep))
    if len(set(header)) != len(header) or re.search(EXCLUDE, first, re.IGNORECASE):
        raise ValueError("duplicate or transformed columns")
    return pd.read_csv(io.BytesIO(data), sep=sep, index_col=0, low_memory=False)


def block(frame, kind, combined):
    pattern = rf"^(?:{kind})[ ._-]+|[ ._-]+(?:{kind})$"
    columns = {
        k: re.sub(pattern, "", k, flags=re.IGNORECASE)
        for k in frame.columns
        if not re.fullmatch(ANNOTATION, k, re.IGNORECASE)
    }
    marked = {k: v for k, v in columns.items() if k != v}
    if combined and not marked:
        raise ValueError("unlabeled columns")
    columns = marked or columns
    if (
        len(set(columns.values())) != len(columns)
        or len(columns) < 3
        or not frame.index.is_unique
        or frame.index.hasnans
    ):
        raise ValueError("ambiguous genes or samples")
    return frame[list(columns)].rename(columns=columns)


def annotation(gse):
    meta = unpack(fetch(base(gse) + f"soft/{gse}_family.soft.gz")).decode(
        errors="replace"
    )
    lines = [
        line
        for line in meta.splitlines()
        if line.startswith("!Sample_data_processing")
        and re.search(r"fpkm|count", line, re.IGNORECASE)
    ]
    if any(re.search(EXCLUDE, line, re.IGNORECASE) for line in lines):
        raise ValueError("transformation in metadata")
    description = next((line for line in lines if "fpkm" in line.lower()), None)
    if not description:
        raise ValueError("missing FPKM metadata")
    return description[:300]


def fpkm_scan(gse, names):
    c, f = pair_files(names)
    urls = [base(gse) + "suppl/" + n for n in (c, f)]
    info = annotation(gse)
    raw = table(urls[0])
    counts = block(raw, COUNT, c == f)
    expr = block(raw if c == f else table(urls[1]), FPKM, c == f)
    if set(counts.columns) != set(expr.columns) or set(counts.index) != set(expr.index):
        raise ValueError("unmatched genes or samples")
    expr = expr.loc[counts.index, counts.columns]
    return dict(
        urls=urls,
        annotation=info,
        **cyclic(counts.to_numpy(dtype=float), expr.to_numpy(dtype=float)),
    )


def geo_sweep(report, rule):
    pool = report["candidates"][rule]
    shadow = report.setdefault("shadow", {}).setdefault(rule, {})
    scan = donor_scan if rule == "2444" else fpkm_scan
    for gse, inputs in pool.items():
        if gse in shadow:
            continue
        if rule == "778" and sum("excluded" not in v for v in shadow.values()) >= 30:
            break
        try:
            result = scan(gse, inputs)
        except (
            requests.RequestException,
            ValueError,
            OSError,
            EOFError,
            KeyError,
        ) as exc:
            result = {"excluded": str(exc), "hits": []}
        shadow[gse] = result
        print(
            gse,
            len(shadow),
            result.get("excluded", result.get("eligible", result.get("collisions"))),
            len(result["hits"]),
            downloaded,
            flush=True,
        )
        AUDIT.write_text(json.dumps(report))


def controls():
    rng = np.random.default_rng(778)
    counts = rng.integers(1, 1000, (800, 4))
    scale = np.array([0.36, 0.42, 0.53, 0.81])
    base = counts * rng.uniform(0.01, 3, (800, 1))
    rotated = base * np.array([np.roll(scale, i % 4) for i in range(len(base))])
    two = base * np.array([np.roll(scale, i % 2) for i in range(len(base))])
    contaminated = rotated.copy()
    contaminated[:41] *= rng.uniform(0.5, 1.5, (41, 4))
    cases = {
        "rotated": rotated,
        "negative": -rotated,
        "fixed": base * scale,
        "two": two,
        "random": base * rng.uniform(0.5, 1.5, base.shape),
        "rounded": rotated.round(2),
        "below_95": contaminated,
    }
    observed = {
        name: bool(cyclic(counts, expr)["hits"]) for name, expr in cases.items()
    }
    if any(hit != (name in {"rotated", "negative"}) for name, hit in observed.items()):
        raise AssertionError(observed)
    return observed


def specs():
    from audit_db import connect

    with connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute("""
            SELECT i.id,i.name,i.description,i.metadata_json,f.paper_id,f.title,f.summary,
                   f.verification_output,f.effective_verdict
            FROM detector_ideas i JOIN findings f ON f.id=(i.metadata_json->>'origin_finding_id')::int
            WHERE i.id IN (560,2444,778)
        """).fetchall()
    if len(rows) != 3:
        raise ValueError("missing origin records")
    return {str(r["id"]): r for r in rows}


def replay():
    donor = "GSE178175"
    return {
        "560": origin_image(),
        "2444": donor_scan(donor, triplets(donor)),
        "778": origin_fpkm(),
    }


def recalled(rule, result):
    if rule == "560":
        return result[
            "sha256"
        ] == "c45dad52b0d1b729bf5f08246119d12fa8d2ce1a56662f185bd9b02f05265e1e" and any(
            sorted(
                (pair["boxes"][0][1] // 10, pair["boxes"][1][1] // 10)
                for pair in h["pairs"]
            )
            == [(41, 41), (50, 50)]
            for h in result["hits"]
        )
    if rule == "2444":
        return any(
            h["samples"] == ["GSM5381311", "GSM5381312"]
            and h["entries"] == 31883275
            and h["dimensions"] == {"features": 33538, "barcodes": 8825}
            for h in result["hits"]
        )
    return result["negative_cells"] == 34536 and any(
        h["covered"] == 18889 and len(h["shifts"]) == 4 for h in result["hits"]
    )


def summarize(report):
    hits = {}
    summary = {}
    for rule, records in report["shadow"].items():
        tested = {k: v for k, v in records.items() if "excluded" not in v}
        hit_map = {k: v["hits"] for k, v in tested.items() if v["hits"]}
        hits[rule] = hit_map
        result = {
            "origin_pass": recalled(rule, report["origins"][rule]),
            "attempts": len(records),
            "tested": len(tested),
            "hit_units": len(hit_map),
            "hit_rate": len(hit_map) / len(tested) if tested else None,
            "precision": None,
            "promotion": False,
            "reason": "manual review pending"
            if hit_map
            else "no shadow hits to estimate precision",
        }
        if rule == "560":
            result.update(
                jpeg=sum(x["jpeg"] for x in tested.values()),
                pdf_pages=sum(x["pages"] for x in tested.values()),
                papers_with_bands=sum(bool(x["bands"]) for x in tested.values()),
                errors=sum(len(x["errors"]) for x in tested.values()),
                max_seconds=max(x["seconds"] for x in tested.values()),
            )
        elif rule == "2444":
            result.update(
                triplets=sum(v["triplets"] for v in tested.values()),
                collisions=sum(v["collisions"] for v in tested.values()),
            )
        else:
            result.update(
                eligible_rows=sum(v["eligible"] for v in tested.values()),
                negative_cells=sum(v["negative_cells"] for v in tested.values()),
            )
        summary[rule] = result
    report["summary"] = summary
    AUDIT.write_text(json.dumps(report, indent=2))
    HITS.write_text(json.dumps(hits, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse the discovery lists and completed scans in the audit report",
    )
    args = parser.parse_args()
    report = json.loads(AUDIT.read_text()) if args.resume else {}
    report["specs"] = specs()
    report["queries"] = QUERIES
    report["synthetic_expected_detections"] = controls()
    if not report.get("origins", {}).keys() >= {"560", "778", "2444"}:
        report["origins"] = replay()
        AUDIT.write_text(json.dumps(report))
    shadow = report.setdefault("shadow", {})
    if "560" not in shadow:
        shadow["560"] = image_sweep()
    for rule in QUERIES:
        discover(report, rule)
        geo_sweep(report, rule)
    summarize(report)


if __name__ == "__main__":
    main()
