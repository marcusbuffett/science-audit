import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from itertools import batched
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests
from audit_db import connect
from scipy.spatial import cKDTree

SCANNER = "batch_v17/geo_sra_genomics_anomaly"
RUN_RULE = "sra_cross_paper_run_or_flowcell_reuse"
SEX_RULE = "geo_sex_label_mismatch"
CLONE_RULE = "geo_expression_column_clone"
DONOR_RULE = "geo_distinct_donor_matrix_barcode_identity"
FPKM_RULE = "geo_fpkm_cyclic_factor_recycling"
JOURNALS = [
    "Nature",
    "Science",
    "Cell",
    "Nat Med",
    "Nat Genet",
    "Nat Immunol",
    "Nat Commun",
    "Cancer Cell",
    "Immunity",
    "Nat Cancer",
    "Nat Biotechnol",
    "Nat Methods",
    "Nature Medicine",
    "Nature Genetics",
    "Nature Immunology",
    "Nature Communications",
]
TOPICS = "genom|transcriptom|gene expression|single.cell|rna.seq|sequencing|epigenom|methylation|chromatin|multi.omics"
ACCESSION = re.compile(r"\b(?:GSE|GSM|SRP|PRJNA|SRR|ERR)\d+\b", re.IGNORECASE)
REUSE = re.compile(
    r"previously|publicly available|downloaded|re-?analy[sz]|external (?:data|cohort)|retrieved",
    re.IGNORECASE,
)
TECH = re.compile(
    r"\btechnical\b|\b(?:tech|array|sequencing|platform)[\s_-]*(?:rep|dup)|\bre-?(?:hybridi[zs]|sequenc|run)|\baliquot\b",
    re.IGNORECASE,
)
FIELDS = (
    "run_accession",
    "study_accession",
    "secondary_study_accession",
    "sample_accession",
    "instrument_model",
    "read_count",
    "base_count",
    "fastq_md5",
    "first_public",
    "sample_alias",
)
ENA = "https://www.ebi.ac.uk/ena/portal/api/filereport"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


@dataclass
class Paper:
    pmcid: str
    pmid: str
    title: str
    journal: str
    citations: int
    year: int
    authors: set = field(default_factory=set)
    accessions: set = field(default_factory=set)
    reused: set = field(default_factory=set)
    claims: dict = field(default_factory=dict)
    s3_key: str | None = None


def _load_checked(path: Path | None) -> set[str]:
    if not path or not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _append_checked(path: Path | None, ids: list[str]) -> None:
    if not path or not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for item in ids:
            fh.write(f"{item}\n")


def candidates(limit, minimum, exclude=()):
    excluded = list(exclude)
    with connect() as db:
        rows = db.execute(
            """
            SELECT pmcid, pmid, title, journal, citations, year, s3_key
            FROM grade_s_candidates
            WHERE NOT is_private AND citations >= %s
              AND (pmcid ~ '^PMC[0-9]+$' OR pmid ~ '^[0-9]+$')
              AND (NOT %s OR NOT (pmcid = ANY(%s)))
            ORDER BY CASE WHEN journal = ANY(%s) THEN
                         CASE WHEN title ~* %s THEN 0 ELSE 1 END ELSE 2 END,
                     citations DESC, pmcid
            LIMIT %s
        """,
            (minimum, bool(excluded), excluded, JOURNALS, TOPICS, limit),
        ).fetchall()
    return {r["pmcid"]: Paper(**r) for r in rows}


class Sources:
    def __init__(self, stats):
        self.http = requests.Session()
        self.http.headers.update(
            {"User-Agent": "AuditScience/1.0 (https://audit.science)"}
        )
        self.stats = stats
        self.next_ncbi = 0
        self.supplement_bytes = 0

    def get(self, source, url, params=None, cap=25_000_000):
        for attempt in range(2):
            supplement = source.startswith("supplement")
            if url.startswith(EUTILS) or supplement:
                if supplement:
                    cap = min(cap, 500_000_000 - self.supplement_bytes)
                    if cap <= 0:
                        self.stats["supplement_budget"] += 1
                        return
                time.sleep(max(0, self.next_ncbi - time.monotonic()))
                started = time.monotonic()
                self.next_ncbi = started + 0.4
            try:
                with self.http.get(
                    url, params=params, stream=True, timeout=20
                ) as response:
                    if response.status_code != 200:
                        self.stats[f"{source}_http_{response.status_code}"] += 1
                        if not attempt and response.status_code in (429, 502, 503, 504):
                            wait = response.headers.get("Retry-After", "2")
                            if wait.isdigit() and int(wait) <= 20:
                                time.sleep(int(wait))
                                continue
                        return None
                    if int(response.headers.get("Content-Length", 0)) > cap:
                        self.stats[source + "_oversize"] += 1
                        return None
                    buf = io.BytesIO()
                    for chunk in response.iter_content(65536):
                        if supplement:
                            self.supplement_bytes += len(chunk)
                            if time.monotonic() - started > 120:
                                self.stats["supplement_timeout"] += 1
                                return
                        if buf.tell() + len(chunk) > cap:
                            self.stats[source + "_oversize"] += 1
                            return None
                        buf.write(chunk)
                    self.stats[source + "_ok"] += 1
                    return buf.getvalue()
            except (requests.RequestException, ValueError) as exc:
                self.stats[f"{source}_{type(exc).__name__}"] += 1
                return None

    def supplement(self, url, cap=8_000_000):
        data = self.get("supplement", url, cap=cap)
        if not data:
            raise ValueError("missing supplement")
        return data

    def ncbi(self, endpoint, **params):
        raw = self.get(
            endpoint, EUTILS + endpoint + ".fcgi", dict(params, retmode="json")
        )
        if raw is None:
            return {}
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "error" not in data:
                return data
        except ValueError:
            pass
        self.stats[endpoint + "_invalid"] += 1
        return {}

    def summaries(self, db, ids):
        for group in batched(sorted(ids), 50):
            result = self.ncbi("esummary", db=db, id=",".join(group)).get("result", {})
            for uid in group:
                if uid in result and "error" not in result[uid]:
                    yield uid, result[uid]
                else:
                    self.stats[db + "_missing_summary"] += 1


def parse_article(paper, raw):
    root = ET.fromstring(raw)
    for author in root.findall("./front/article-meta/contrib-group/contrib"):
        if author.get("contrib-type", "author") == "author":
            name = author.findtext(".//surname") or author.findtext("collab")
            if name:
                paper.authors.add(name.strip().casefold())
    for p in root.iter("p"):
        text = " ".join("".join(p.itertext()).split())
        ids = set(ACCESSION.findall(text.upper()))
        for link in p.iter():
            for value in link.attrib.values():
                ids.update(ACCESSION.findall(value.upper()))
        paper.accessions.update(ids)
        if REUSE.search(text):
            paper.reused.update(ids)
        elif ids and re.search(r"\bprospectiv(?:e|ely)\b", text, re.IGNORECASE):
            match = re.search(
                r"\b(?:collect(?:ed|ion)|recruit(?:ed|ment)|enroll?(?:ed|ment)|accrued)\b[^.;]{0,65}?\b(20\d{2})\b",
                text,
                re.IGNORECASE,
            )
            if match and len(set(re.findall(r"\b20\d{2}\b", text))) == 1:
                for acc in ids:
                    paper.claims[acc] = (int(match[1]), text[:1500])
    for tag in ("accession", "object-id", "ext-link", "td", "named-content"):
        for node in root.iter(tag):
            values = ["".join(node.itertext()), *node.attrib.values()]
            paper.accessions.update(ACCESSION.findall(" ".join(values).upper()))


def article(paper):
    stats = Counter()
    sources = Sources(stats)
    with sources.http:
        raw = sources.get(
            "xml",
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{paper.pmcid}/fullTextXML",
        )
        if not raw and re.fullmatch(
            r"PMC\d+\.\d+/PMC\d+\.\d+\.xml", paper.s3_key or ""
        ):
            raw = sources.get(
                "pmc_archive",
                "https://pmc-oa-opendata.s3.amazonaws.com/" + paper.s3_key,
            )
    if raw:
        try:
            parse_article(paper, raw)
            stats["xml_parsed"] += 1
            stats["xml_accessions"] += len(paper.accessions)
        except (ET.ParseError, LookupError, ValueError):
            stats["xml_invalid"] += 1
    return stats


def discover(papers, sources, max_links):
    stats = sources.stats
    ids = {"pmc": defaultdict(list), "pubmed": defaultdict(list)}
    for paper in papers.values():
        if paper.pmid and paper.pmid.isdigit():
            ids["pubmed"][paper.pmid].append(paper)
        if re.fullmatch(r"PMC\d+", paper.pmcid):
            ids["pmc"][paper.pmcid[3:]].append(paper)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for counts in pool.map(
            article, (p for group in ids["pmc"].values() for p in group)
        ):
            stats.update(counts)
    for uid, item in sources.summaries("pubmed", ids["pubmed"]):
        for paper in ids["pubmed"][uid]:
            for author in item.get("authors", []):
                name = re.sub(r"\s+[A-Z]+$", "", author.get("name", "")).strip()
                if name:
                    paper.authors.add(name.casefold())

    links = {"gds": defaultdict(set), "sra": defaultdict(set)}
    for src, dst in (("pmc", "gds"), ("pubmed", "gds"), ("pubmed", "sra")):
        name = src + "_" + dst
        for group in batched(ids[src], 25):
            result = sources.ncbi(
                "elink", dbfrom=src, db=dst, id=list(group), linkname=name
            )
            for row in result.get("linksets", []):
                if len(row.get("ids", [])) != 1 or "error" in row:
                    stats["elink_invalid"] += 1
                    continue
                for db in row.get("linksetdbs", []):
                    if db.get("linkname") != name:
                        continue
                    targets = db.get("links", [])
                    stats[name + "_links"] += len(targets)
                    stats[name + "_omitted"] += max(0, len(targets) - max_links)
                    for paper in ids[src][str(row["ids"][0])]:
                        for uid in targets[:max_links]:
                            links[dst][str(uid)].add(paper.pmcid)
    for paper in papers.values():
        samples = sorted(a for a in paper.accessions if a.startswith("GSM"))
        stats["GSM_omitted"] += max(0, len(samples) - max_links)
        for acc in samples[:max_links]:
            links["gds"][str(300000000 + int(acc[3:]))].add(paper.pmcid)
    for uid, item in sources.summaries("gds", links["gds"]):
        found = {item.get("accession", ""), item.get("bioproject", "")}
        found.update("GSE" + n for n in re.findall(r"\d+", item.get("gse") or ""))
        for pid in links["gds"][uid]:
            paper = papers[pid]
            valid = {acc for acc in found if acc and ACCESSION.fullmatch(acc)}
            paper.accessions.update(valid)
            if item.get("accession") in paper.reused:
                paper.reused.update(valid)
    for uid, item in sources.summaries("sra", links["sra"]):
        studies = re.findall(r'<Study acc="(SRP\d+)"', item.get("expxml", ""))
        for pid in links["sra"][uid]:
            papers[pid].accessions.update(
                studies or ACCESSION.findall(item.get("runs", ""))
            )
    stats["papers_with_accessions"] = sum(bool(p.accessions) for p in papers.values())
    stats["papers_with_authors"] = sum(bool(p.authors) for p in papers.values())


def owners(papers, prefixes, limit, stats):
    result = defaultdict(list)
    for paper in papers.values():
        matches = [acc for acc in paper.accessions if acc.startswith(prefixes)]
        matches.sort(key=lambda a: (a not in paper.claims, a in paper.reused, a))
        stats[prefixes[0] + "_omitted"] += max(0, len(matches) - limit)
        for acc in matches[:limit]:
            result[acc].append(paper)
    return result


def ena_runs(sources, acc):
    raw = sources.get(
        "ena",
        ENA,
        {
            "accession": acc,
            "result": "read_run",
            "format": "tsv",
            "fields": ",".join(FIELDS),
        },
    )
    if not raw:
        return
    rows = csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig", "replace")), delimiter="\t"
    )
    try:
        if not set(FIELDS).issubset(rows.fieldnames or ()):
            sources.stats["ena_invalid"] += 1
            return
        for row in rows:
            if not row.get("run_accession") or None in row.values():
                sources.stats["ena_invalid_rows"] += 1
                continue
            for key in ("read_count", "base_count"):
                row[key] = int(row[key]) if row[key].isdigit() else 0
            yield row
    except csv.Error:
        sources.stats["ena_invalid"] += 1


def run_hits(papers, sources, limit):
    seen = set()
    index = defaultdict(list)
    targets = owners(papers, ("SRP", "PRJNA", "SRR", "ERR"), limit, sources.stats)
    sources.stats["ena_accessions"] = len(targets)
    for acc, linked in sorted(targets.items()):
        for run in ena_runs(sources, acc):
            sources.stats["ena_rows"] += 1
            rid, study = run["run_accession"], run["study_accession"]
            keys = [
                ("fastq_md5", digest)
                for digest in set(run["fastq_md5"].lower().split(";"))
                if re.fullmatch("[0-9a-f]{32}", digest)
                and digest != "d41d8cd98f00b204e9800998ecf8427e"
            ]
            if run["read_count"] >= 100_000 and run["base_count"] > 0:
                keys.append(("read_base_count", (run["read_count"], run["base_count"])))
            for paper in linked:
                pid = paper.pmcid
                aliases = {rid, study, run["secondary_study_accession"], acc}
                if aliases & paper.reused or TECH.search(
                    run["sample_alias"].replace("_", " ")
                ):
                    sources.stats["reused_or_technical_runs"] += 1
                    continue
                if (pid, rid) in seen:
                    sources.stats["duplicate_run_links"] += 1
                    continue
                seen.add((pid, rid))
                try:
                    released = date.fromisoformat(run["first_public"][:10]).year
                except ValueError:
                    released = None
                if released and paper.year and released > paper.year + 1:
                    sources.stats["late_project_additions"] += 1
                    continue
                sources.stats["paper_runs"] += 1
                for ref in sorted(aliases & paper.claims.keys()):
                    year, quote = paper.claims[ref]
                    if released and released <= year - 2:
                        yield (
                            pid,
                            {
                                "rule": RUN_RULE,
                                "reason": "release_before_collection",
                                "run": run,
                                "accession": ref,
                                "collection_year": year,
                                "claim": quote,
                            },
                        )
                        break
                if not study or not paper.authors:
                    continue
                matches = {}
                for key in sorted(keys):
                    for other, previous in index[key]:
                        if (
                            other.pmcid == pid
                            or other.authors & paper.authors
                            or previous["study_accession"] == study
                            or previous["run_accession"] == rid
                            or (
                                run["sample_accession"]
                                and previous["sample_accession"]
                                == run["sample_accession"]
                            )
                        ):
                            continue
                        pair = other.pmcid, previous["run_accession"]
                        if pair not in matches:
                            matches[pair] = {
                                "rule": RUN_RULE,
                                "other_paper": other.pmcid,
                                "run": run,
                                "other_run": previous,
                                "matches": {},
                            }
                        matches[pair]["matches"].setdefault(key[0], []).append(key[1])
                    index[key].append((paper, run))
                for evidence in matches.values():
                    yield pid, evidence


PROBES = {
    "XIST": "214218_s_at 221728_x_at 224588_at 224589_at 224590_at 227671_at 235446_at 243712_at ILMN_1764573",
    "RPS4Y1": "201909_at ILMN_1783142",
    "DDX3Y": "1570359_at 1570360_s_at 205000_at 205001_s_at ILMN_1732039",
    "KDM5D": "206700_s_at ILMN_1685690",
    "UTY": "208067_x_at 210322_x_at 211149_at ILMN_1651456 ILMN_1739587 ILMN_2264634",
    "EIF1AY": "204409_s_at 204410_at ILMN_1755537 ILMN_2228976",
}
MARKERS = {
    probe.upper(): gene
    for gene, probes in PROBES.items()
    for probe in [gene, *probes.split()]
}
SEX = re.compile(
    r"(?:(?:donor |patient |subject |biological )?(?:sex|gender)\s*[:=]\s*)?(male|female|m|f)",
    re.IGNORECASE,
)
BIO = re.compile(
    r"(?:subject|patient|donor|individual|participant|condition|treatment|disease|tissue|group|phenotype|genotype|strain|cell type|cell line|sex|gender|status|time ?point|source)",
    re.IGNORECASE,
)


@dataclass
class Matrix:
    url: str
    samples: list
    labels: list
    sex: list
    genes: dict
    values: np.ndarray
    platform: str
    projects: set


def parse_matrix(raw, url, processing):
    labels = defaultdict(list)
    projects = set()
    samples = []
    genes = {}
    values = io.BytesIO()
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        size = 0
        while line := stream.readline(8_000_001):
            size += len(line)
            if size > 200_000_000 or len(line) > 8_000_000:
                raise OverflowError
            if line.startswith(b"!series_matrix_table_end"):
                break
            if line.startswith(b"!Series_relation"):
                projects.update(
                    ACCESSION.findall(line.decode(errors="replace").upper())
                )
            if line.startswith(b"!Sample_data_processing"):
                processing.update(v.strip('" ') for v in line.decode(errors="replace").rstrip().split("\t")[1:])
            if not samples and not line.startswith(
                (b"!Sample_", b'"ID_REF"', b"ID_REF")
            ):
                continue
            fields = line.decode("utf-8", "replace").rstrip("\r\n").split("\t")
            key = fields[0].strip('"')
            if not samples:
                row = [v.strip('" ').replace('""', '"') for v in fields[1:]]
                if key == "ID_REF":
                    samples = row
                    if not all(re.fullmatch("GSM[0-9]+", s) for s in samples):
                        raise ValueError
                elif key in (
                    "!Sample_title",
                    "!Sample_characteristics_ch1",
                    "!Sample_source_name_ch1",
                    "!Sample_platform_id",
                    "!Sample_geo_accession",
                ):
                    labels[key].append(row)
                continue
            if len(fields) != len(samples) + 1 or not key or key in genes:
                continue
            try:
                vector = np.array(fields[1:], dtype=float)
            except ValueError:
                vector = np.array(
                    [
                        v.strip('" ')
                        if v.strip('" ').lower() not in ("", "na", "null", "n/a")
                        else "nan"
                        for v in fields[1:]
                    ],
                    dtype=float,
                )
            genes[key] = len(genes)
            values.write(vector.tobytes())
    if not samples:
        raise ValueError
    if (
        labels["!Sample_geo_accession"]
        and labels["!Sample_geo_accession"][0] != samples
    ):
        raise ValueError
    annotations = [{} for _ in samples]
    sexes = [set() for _ in samples]
    for key, rows in labels.items():
        for j, row in enumerate(rows):
            if len(row) != len(samples):
                raise ValueError
            for i, value in enumerate(row):
                if key == "!Sample_characteristics_ch1":
                    if match := SEX.fullmatch(value):
                        sexes[i].add(match[1][0].upper())
                    name, sep, desc = value.partition(":")
                    annotations[i][
                        name.strip().lower() if sep else f"annotation{j}"
                    ] = desc.strip() if sep else value
                elif key in ("!Sample_title", "!Sample_source_name_ch1"):
                    annotations[i]["title" if key == "!Sample_title" else "source"] = (
                        value
                    )
    platforms = (
        set(labels["!Sample_platform_id"][0])
        if labels["!Sample_platform_id"]
        else set()
    )
    return Matrix(
        url,
        samples,
        annotations,
        [next(iter(x)) if len(x) == 1 else None for x in sexes],
        genes,
        np.frombuffer(values.getvalue(), dtype=float).reshape(len(genes), len(samples)),
        platforms.pop() if len(platforms) == 1 else "",
        projects,
    )


def matrices(sources, gse, processing):
    directory = base(gse) + "matrix/"
    listing = sources.get("geo_index", directory)
    if not listing:
        return
    files = sorted(
        set(
            re.findall(
                rf'href="({gse}(?:-GPL\d+)?_series_matrix\.txt\.gz)"',
                listing.decode(errors="replace"),
            )
        )
    )
    if not files:
        sources.stats["geo_no_matrix"] += 1
    for filename in files:
        url = directory + filename
        raw = sources.get("geo", url)
        if raw is None:
            continue
        try:
            matrix = parse_matrix(raw, url, processing)
        except (OSError, EOFError, ValueError, zlib.error, OverflowError) as exc:
            sources.stats["geo_parse_" + type(exc).__name__] += 1
            continue
        sources.stats["matrices_parsed"] += 1
        sources.stats["matrix_samples"] += len(matrix.samples)
        sources.stats["matrix_rows"] += len(matrix.genes)
        yield matrix


def sex_hit(matrix):
    use = [
        i for i, sex in enumerate(matrix.sex) if sex and not technical(matrix.labels[i])
    ]
    if len(use) < 10 or len({matrix.sex[i] for i in use}) != 2:
        return
    markers = defaultdict(list)
    probes = []
    for probe, row in matrix.genes.items():
        symbol = MARKERS.get(probe.upper())
        if symbol:
            vector = matrix.values[row, use]
            if np.isfinite(vector).all() and vector.std() > 0:
                markers[symbol].append((vector - vector.mean()) / vector.std())
                probes.append(probe)
    if "XIST" not in markers or len(markers) < 2:
        return
    x = np.median(markers.pop("XIST"), axis=0)
    y = np.median([np.median(rows, axis=0) for rows in markers.values()], axis=0)
    score = x - y
    order = np.argsort(score)
    cut = 1 + int(np.argmax(np.diff(score[order])))
    if min(cut, len(use) - cut) < 2:
        return
    male, female = order[:cut], order[cut:]
    gaps = {}
    for name, axis in (("XIST", x), ("Y", -y), ("contrast", score)):
        low, high = axis[male], axis[female]
        pooled = np.sqrt(
            (
                (low - low.mean()) @ (low - low.mean())
                + (high - high.mean()) @ (high - high.mean())
            )
            / (len(use) - 2)
        )
        gap = float(high.min() - low.max())
        if gap <= 0 or gap < 2.5 * pooled:
            return
        gaps[name] = {"gap": gap, "within_group_sd": float(pooled)}
    mismatches = []
    for pos, i in enumerate(use):
        inferred = "F" if score[pos] >= score[female].min() else "M"
        if inferred != matrix.sex[i]:
            mismatches.append(
                {
                    "sample": matrix.samples[i],
                    "annotated": matrix.sex[i],
                    "marker_group": inferred,
                    "xist_z": float(x[pos]),
                    "y_z": float(y[pos]),
                }
            )
    if len(mismatches) >= 3 and 5 * len(mismatches) >= len(use):
        return {
            "rule": SEX_RULE,
            "matrix": matrix.url,
            "probes": probes,
            "gaps": gaps,
            "evaluated": len(use),
            "mismatches": mismatches,
            "systematic_swap": len(mismatches) == len(use),
        }


def technical(label):
    return bool(
        TECH.search(" ".join(f"{k} {v}" for k, v in label.items()).replace("_", " "))
    )


def distinctions(a, b):
    differences = {}
    for key in sorted(a.keys() & b.keys()):
        if not BIO.search(key) and key != "title":
            continue
        first, second = a[key], b[key]
        if not first or not second or first.casefold() == second.casefold():
            continue
        if key == "title":
            if not re.search(
                r"subject|donor|patient|individual|control|treated|case|condition|participant|sample|tumou?r|normal",
                first + " " + second,
                re.IGNORECASE,
            ):
                continue
            stripped = [
                re.sub(r"[ _-]*rep(?:licate)?[ _-]*\d+$", "", v, flags=re.IGNORECASE)
                for v in (first, second)
            ]
            if stripped[0].casefold() == stripped[1].casefold():
                continue
        differences[key] = [first, second]
    return differences


def similarity(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 500:
        return
    x, y = a[valid], b[valid]
    informative = (x != 0) | (y != 0)
    if informative.sum() < 100:
        return
    centered_x, centered_y = x - x.mean(), y - y.mean()
    norm = np.sqrt(np.sum(centered_x**2) * np.sum(centered_y**2))
    if not np.isfinite(norm) or norm == 0:
        return
    r = float(np.sum(centered_x * centered_y) / norm)
    nonzero = (x != 0) & (y != 0)
    if not nonzero.any():
        return
    scale = float(np.median(y[nonzero] / x[nonzero]))
    same = np.isclose(y, scale * x, rtol=1e-10, atol=0) & informative
    fraction = float(same.sum() / informative.sum())
    if not np.isfinite(scale) or scale <= 0 or (r < 0.99999 and fraction < 0.9):
        return
    if min(np.unique(x).size, np.unique(y).size) < 100:
        return
    return {
        "genes": len(x),
        "correlation": min(1.0, r),
        "scale": scale,
        "matched": int(same.sum()),
        "informative": int(informative.sum()),
        "match_fraction": fraction,
    }


def clone_hits(left, right):
    if any(len(m.samples) < 4 or len(m.genes) < 500 for m in (left, right)):
        return
    if left is right:
        a = b = left.values.T
    else:
        ids = sorted(left.genes.keys() & right.genes.keys())
        if left.platform and right.platform and left.platform != right.platform:
            ids = [
                gene for gene in ids if re.fullmatch(r"[A-Za-z][A-Za-z0-9.-]*", gene)
            ]
        if len(ids) < 500:
            return
        a, b = (m.values[[m.genes[k] for k in ids]].T for m in (left, right))
    for i, label in enumerate(left.labels):
        if technical(label):
            continue
        for j in range(i + 1 if left is right else 0, len(right.samples)):
            if left.samples[i] == right.samples[j] or technical(right.labels[j]):
                continue
            diff = distinctions(label, right.labels[j])
            if diff and (match := similarity(a[i], b[j])):
                yield dict(
                    rule=CLONE_RULE,
                    matrices=[left.url, right.url],
                    samples=[left.samples[i], right.samples[j]],
                    differences=diff,
                    **match,
                )


def unpack(raw, limit=80_000_000):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as z:
        data = z.read(limit + 1)
        if len(data) > limit:
            raise ValueError("expanded size limit")
        return data


def base(gse):
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/"


def triplets(sources, gse):
    listing = sources.supplement(base(gse) + "suppl/filelist.txt").decode().splitlines()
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


def verify_triplet(sources, urls, sizes):
    digests = {}
    dimensions = {}
    for kind in ("barcodes", "features", "matrix"):
        u, v = urls[kind]
        data = sources.supplement(u, sizes[kind][0])
        other = sources.supplement(v, sizes[kind][1])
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


def donor_scan(sources, gse):
    groups = triplets(sources, gse)
    by_size = defaultdict(list)
    for label, fileset in groups.items():
        by_size[fileset["matrix"][1]].append(label)
    pairs = []
    for group in by_size.values():
        if len(group) > 51:
            raise ValueError("collision budget")
        for pair in itertools.combinations(group, 2):
            if re.match(r"GSM\d+", pair[0])[0] != re.match(r"GSM\d+", pair[1])[0]:
                pairs.append(pair)
                if len(pairs) > 50:
                    raise ValueError("collision budget")
    sources.stats["geo_triplets"] += len(groups)
    sources.stats["geo_size_collisions"] += len(pairs)
    if not pairs:
        return
    text = unpack(sources.supplement(base(gse) + f"soft/{gse}_family.soft.gz")).decode()
    series = "\n".join(
        line for line in text.splitlines() if line.startswith("!Series_")
    )
    samples = {k: v for k, v in re.findall(r"\^SAMPLE = (GSM\d+)\n([^\^]+)", text)}
    for pair in pairs:
        ids = [re.match(r"GSM\d+", k)[0] for k in pair]
        sections = [samples[k] for k in ids]
        donors = list(map(sample_info, sections))
        record = {"samples": ids, "donors": donors}
        combined = "\n".join([series, *sections])
        if TECH.search(combined) or re.search(
            r"\b(?:pool(?:ed|ing)?|multiplexed|demultiplex\w*|technical replicate\w*|re-?run\w*|aliase?s?|(?:joint|merged|combined|shared) (?:count |expression )?(?:matri\w+|librar\w+))\b",
            combined,
            re.IGNORECASE,
        ):
            continue
        if not conflict(*donors):
            continue
        if not re.search(r"10[xX]|cell ?ranger|chromium", combined, re.IGNORECASE):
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
        if "excluded" in record or any(
            size <= 0 or size > 160_000_000
            for pair_sizes in sizes.values()
            for size in pair_sizes
        ):
            continue
        verified = verify_triplet(sources, urls, sizes)
        if "excluded" not in verified:
            yield {"rule": DONOR_RULE, "series": gse, **record, **verified}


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


EXCLUDE = r"logged|log[ _.-]?scale|centred|log(?:2|10)?[(_ .-]*(?:transformed|fpkm|count)|(?:fpkm|count)s?[_ .-]*log|centered|imput|residual|rounded|z[_ .-]?score|normalized[_ .-]*counts?"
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
    return None


def table(sources, url, ranges=None):
    data = sources.supplement(url, 20_000_000)
    if url.endswith(".gz"):
        data = unpack(data, 120_000_000)
    first = io.BytesIO(data).readline(1_000_001).decode("utf-8-sig")
    if len(first) > 1_000_000 or re.search(EXCLUDE, first, re.IGNORECASE):
        raise ValueError("oversized or transformed header")
    sep = "\t" if "\t" in first else ","
    header = next(csv.reader([first], delimiter=sep), [])
    if not header:
        raise ValueError("empty header")
    if ranges:
        c, d, f, g = [ord(letter.upper()) - ord("A") for letter in ranges]
        if (
            not (0 < c <= d < f <= g < len(header))
            or header[c : d + 1] != header[f : g + 1]
        ):
            raise ValueError("unmatched declared sample blocks")
        header = (
            [header[0]]
            + ["count_" + k for k in header[c : d + 1]]
            + ["fpkm_" + k for k in header[f : g + 1]]
        )
        if len(set(header)) != len(header):
            raise ValueError("duplicate samples")
        frame = pd.read_csv(
            io.BytesIO(data),
            sep=sep,
            index_col=0,
            usecols=[0, *range(c, d + 1), *range(f, g + 1)],
            low_memory=False,
        )
        frame.columns = header[1:]
        return frame
    if len(set(header)) != len(header):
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


def fpkm_scan(sources, gse, names, processing):
    if not names:
        return
    if not any("fpkm" in line.lower() for line in processing):
        meta = unpack(
            sources.supplement(base(gse) + f"soft/{gse}_family.soft.gz")
        ).decode(errors="replace")
        processing = processing | {
            line
            for line in meta.splitlines()
            if line.startswith("!Sample_data_processing")
        }
    lines = sorted(
        line for line in processing if re.search(r"fpkm|count", line, re.IGNORECASE)
    )
    if any(re.search(EXCLUDE, line, re.IGNORECASE) for line in lines):
        return
    info = next((line for line in lines if "fpkm" in line.lower()), None)
    if not info:
        return
    ranges = re.search(
        r"counts? \(columns? ([A-Z])-([A-Z])\) and FPKM(?: values)? \(columns? ([A-Z])-([A-Z])\)",
        " ".join(lines),
        re.IGNORECASE,
    )
    if ranges and len(names) == 1 and not re.search(EXCLUDE, names[0], re.IGNORECASE):
        c = f = names[0]
    else:
        pair = pair_files(names)
        if not pair:
            return
        c, f = pair
        ranges = None
    urls = [base(gse) + "suppl/" + n for n in (c, f)]
    raw = table(sources, urls[0], ranges.groups() if ranges else None)
    counts = block(raw, COUNT, c == f)
    expr = block(raw if c == f else table(sources, urls[1]), FPKM, c == f)
    if set(counts.columns) != set(expr.columns) or set(counts.index) != set(expr.index):
        raise ValueError("unmatched genes or samples")
    expr = expr.loc[counts.index, counts.columns]
    result = cyclic(counts.to_numpy(dtype=float), expr.to_numpy(dtype=float))
    sources.stats["geo_fpkm_pairs"] += 1
    for hit in result.pop("hits"):
        yield {
            "rule": FPKM_RULE,
            "series": gse,
            "urls": urls,
            "annotation": (ranges[0] if ranges else info[:300]),
            "sample_names": list(counts.columns),
            **result,
            **hit,
        }


def supplement_hits(sources, gse, processing):
    listing = sources.get("supplement_index", base(gse) + "suppl/", cap=1_000_000)
    if not listing:
        return
    files = re.findall(r'href="([^"/]+)"', listing.decode(errors="replace"))
    scans = []
    if "filelist.txt" in files:
        scans.append(donor_scan(sources, gse))
    names = [
        name
        for name in files
        if re.search(r"\.(?:csv|txt|tab|tsv)(?:\.gz)?$", name, re.IGNORECASE)
        and name != "filelist.txt"
    ]
    if any(re.search(FPKM, name, re.IGNORECASE) for name in names) or any(
        "fpkm" in line.lower() for line in processing
    ):
        scans.append(fpkm_scan(sources, gse, names, processing))
    for scan in scans:
        try:
            yield from scan
        except (
            OSError,
            EOFError,
            ValueError,
            zlib.error,
            OverflowError,
            KeyError,
            csv.Error,
        ) as exc:
            sources.stats["geo_supplement_" + type(exc).__name__] += 1


def geo_hits(papers, sources, limit):
    previous = []
    targets = owners(papers, ("GSE",), limit, sources.stats)
    sources.stats["geo_series"] = len(targets)
    for gse, linked in sorted(targets.items()):
        owners_for_review = [paper for paper in linked if gse not in paper.reused]
        processing = set()
        for matrix in matrices(sources, gse, processing):
            for paper in linked:
                paper.accessions.update(matrix.projects)
                if gse in paper.reused:
                    paper.reused.update(matrix.projects)
            if not owners_for_review:
                sources.stats["reused_matrices"] += 1
                continue
            if not matrix.genes:
                sources.stats["empty_matrices"] += 1
                continue
            if sum(bool(s) for s in matrix.sex) >= 10:
                sources.stats["sex_annotated_matrices"] += 1
                if hit := sex_hit(matrix):
                    for paper in owners_for_review:
                        yield paper.pmcid, hit
            if len(matrix.genes) < 500 or len(matrix.samples) < 4:
                continue
            sources.stats["clone_eligible_matrices"] += 1
            previous.append((matrix, [p.pmcid for p in owners_for_review]))
            for other, other_papers in previous:
                for hit in clone_hits(matrix, other):
                    if matrix is not other:
                        hit["other_papers"] = other_papers
                    for paper in owners_for_review:
                        yield paper.pmcid, hit

        if owners_for_review:
            for hit in supplement_hits(sources, gse, processing):
                for paper in owners_for_review:
                    yield paper.pmcid, hit


def enqueue(records):
    inserted = {}
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(99001)")
        for record in records:
            pid = record["paper_id"]
            row = db.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                SELECT %s, %s, %s, 'new', %s, %s::jsonb, FALSE
                WHERE NOT EXISTS (SELECT 1 FROM findings WHERE paper_id = %s)
                  AND NOT EXISTS (SELECT 1 FROM scanner_hits WHERE paper_id = %s AND scanner_name = %s)
                RETURNING id
            """,
                (
                    pid,
                    record["scanner_name"],
                    record["score"],
                    record["summary"],
                    json.dumps(record["evidence_json"]),
                    pid,
                    pid,
                    record["scanner_name"],
                ),
            ).fetchone()
            if row:
                inserted[row["id"]] = (
                    record["scanner_name"],
                    json.loads(json.dumps(record["evidence_json"])),
                )
    if inserted:
        with connect() as db:
            rows = db.execute(
                "SELECT id, scanner_name, evidence_json FROM scanner_hits WHERE id = ANY(%s)",
                (list(inserted),),
            ).fetchall()
            if {
                r["id"]: (r["scanner_name"], r["evidence_json"]) for r in rows
            } != inserted:
                raise RuntimeError("Scanner hit readback failed")
    return len(inserted)


def main():
    parser = argparse.ArgumentParser(
        description="Screen linked GEO matrices and ENA runs for manual review."
    )
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--min-citations", type=int, default=10)
    parser.add_argument(
        "--max-links",
        type=int,
        default=20,
        help="Per paper and link type, including large consortia",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write one JSONL record per flagged paper and scanner (default stdout)",
    )
    parser.add_argument(
        "--checked-file",
        type=Path,
        help="Persist checked paper IDs to skip on future runs",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Read only (default)")
    mode.add_argument(
        "--enqueue", action="store_true", help="Queue new hits for review"
    )
    args = parser.parse_args()
    if args.limit < 1 or args.max_links < 1 or args.min_citations < 0:
        parser.error("Limits must be positive and minimum citations nonnegative")
    checked = _load_checked(args.checked_file)
    papers = candidates(args.limit, args.min_citations, checked)
    stats = Counter(
        papers=len(papers),
        sex_annotated_matrices=0,
        clone_eligible_matrices=0,
        paper_runs=0,
    )
    sources = Sources(stats)
    discover(papers, sources, args.max_links)
    hits = defaultdict(list)
    for scan in (geo_hits, run_hits):
        for pid, evidence in scan(papers, sources, args.max_links):
            stats[evidence["rule"]] += 1
            rule = evidence["rule"]
            scanner = (
                f"batch_v20/{rule}" if rule in (DONOR_RULE, FPKM_RULE) else SCANNER
            )
            hits[pid, scanner].append(evidence)
    sources.http.close()
    records = []
    for (pid, scanner), events in hits.items():
        p = papers[pid]
        counts = Counter(e["rule"] for e in events)
        names = {
            DONOR_RULE: "identical GEO matrices and barcodes across distinct donors",
            FPKM_RULE: "GEO matrices with cyclic FPKM factors",
            SEX_RULE: "GEO sex-label discrepancies",
            CLONE_RULE: "matching GEO expression pairs",
            RUN_RULE: "SRA run matches or release-date discrepancies",
        }
        summary = ", ".join(f"{n} {names[rule]}" for rule, n in counts.items())
        evidence = {
            "rule": scanner.split("/")[1],
            "title": p.title,
            "journal": p.journal,
            "year": p.year,
            "citations": p.citations,
            "pmid": p.pmid,
            "events": events,
        }
        records.append(
            {
                "paper_id": pid,
                "scanner_name": scanner,
                "score": 0.95,
                "summary": summary,
                "evidence_json": evidence,
            }
        )
    output = args.out.open("w", encoding="utf-8") if args.out else sys.stdout
    try:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=output)
    finally:
        if args.out:
            output.close()
    stats["flagged_papers"] = len({pid for pid, _ in hits})
    stats["supplement_bytes"] = sources.supplement_bytes
    stats["enqueued"] = enqueue(records) if args.enqueue and records else 0
    _append_checked(args.checked_file, list(papers.keys()))
    print(json.dumps(dict(stats), sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
