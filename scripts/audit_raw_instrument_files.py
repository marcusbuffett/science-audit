import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from functools import cached_property
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
from audit_db import ROOT, connect, get_env
from lxml import etree
from psycopg.types.json import Jsonb

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{}"
CIF = "https://files.rcsb.org/download/{}.cif.gz"
XRAY = "X-RAY DIFFRACTION"
FLAGSHIPS = ["Nature", "Science", "Cell"]
JOURNALS = FLAGSHIPS + [
    "Nat. Struct. Mol. Biol.",
    "Nat Struct Mol Biol",
    "Mol. Cell",
    "Mol Cell",
    "Proc. Natl. Acad. Sci. U.S.A.",
    "Proc Natl Acad Sci U S A",
    "Nat. Commun.",
    "Nat. Med.",
    "Nat. Chem. Biol.",
    "Nat. Biotechnol.",
    "Nat. Cell Biol.",
    "Nat. Immunol.",
    "Sci. Adv.",
    "Cell Rep.",
    "Elife",
]
SCANNERS = {"fcs": "batch_v17/fcs_raw_forensics", "pdb": "batch_v17/pdb_crystallography_anomaly"}
PROTEIN = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "MSE",
    "SEC",
}
MIB = 1024 * 1024


def fetch(url, limit=20 * MIB, params=None):
    with requests.get(
        url,
        params=params,
        stream=True,
        timeout=(8, 40),
        headers={"User-Agent": "AuditScienceForensics/1.7 (+https://audit.science)"},
    ) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(65536):
            if len(data) + len(chunk) > limit:
                raise ValueError("download exceeds limit")
            data.extend(chunk)
        return data


def failed(stats, source, exc):
    stats["errors"] += 1
    reason = type(exc).__name__
    if isinstance(exc, requests.HTTPError):
        reason += f" {exc.response.status_code}"
    elif isinstance(exc, ValueError) and not isinstance(exc, requests.RequestException):
        reason += f" {str(exc)[:100]}"
    print(json.dumps({"source": source, "error": reason}), file=sys.stderr)


def matching_blocks(arrays, size):
    anchors = defaultdict(list)
    half = size // 2
    for key, rows in arrays.items():
        if len(rows) < size:
            continue
        bits = rows.astype("<f8", copy=False).reshape(len(rows), -1).view("<u8")
        mixed = (bits ^ (bits >> 29)) * np.uint64(0x9E3779B97F4A7C15)
        sums = np.cumsum(mixed.sum(axis=1), dtype=np.uint64)
        windows = sums[half - 1 :].copy()
        windows[1:] -= sums[:-half]
        seen = set()
        for j, value in enumerate(windows.tolist()):
            for other, i in anchors.get((bits.shape[1], value), ()):
                if other in seen:
                    continue
                prev = arrays[other]
                if not np.array_equal(prev[i : i + half], rows[j : j + half]):
                    continue
                a, b, n = i, j, half
                while a and b and np.array_equal(prev[a - 1], rows[b - 1]):
                    a -= 1
                    b -= 1
                    n += 1
                while a + n < len(prev) and b + n < len(rows) and np.array_equal(prev[a + n], rows[b + n]):
                    n += 1
                if n >= size and len(np.unique(rows[b : b + n], axis=0)) >= 10:
                    seen.add(other)
                    yield other, key, a, b, n
        for i in range(0, len(windows), half):
            if np.any(rows[i : i + half] != rows[i]):
                anchors[bits.shape[1], int(windows[i])].append((key, i))


@dataclass
class Tube:
    name: str
    meta: dict
    events: np.ndarray
    digest: str

    def timestamp(self, field):
        date = self.meta.get("$DATE", "")
        clock = self.meta.get(field, "")
        for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d"):
            try:
                base = datetime.strptime(date, fmt)
                parts = re.fullmatch(r"(\d{1,2}):(\d\d):(\d\d)(?:[.:](\d+))?", clock)
                if parts:
                    h, m, s, fraction = parts.groups()
                    return base.replace(
                        hour=int(h),
                        minute=int(m),
                        second=int(s),
                        microsecond=int(((fraction or "") + "000000")[:6]),
                    )
            except ValueError:
                continue

    @cached_property
    def interval(self):
        start, end = self.timestamp("$BTIM"), self.timestamp("$ETIM")
        if start and end and end < start:
            end += timedelta(days=1)
        return start, end

    @cached_property
    def day(self):
        for label in (self.name, self.meta.get("$FIL", "")):
            match = re.search(r"(?i)(?<![a-z])day[ _-]*(\d{1,5})(?![a-z0-9])", label)
            if match:
                return int(match[1]), (label[: match.start()] + label[match.end() :]).casefold()

    @cached_property
    def evidence(self):
        fields = ("$FIL", "$CYT", "$CYTSN", "$DATE", "$BTIM", "$ETIM", "$TOT", "$PAR", "$DATATYPE")
        return {
            "file": self.name,
            "data_sha256": self.digest,
            **{k: self.meta[k] for k in fields if k in self.meta},
        }


def parse_fcs(data, name):
    if len(data) < 58 or data[:6] not in (b"FCS2.0", b"FCS3.0", b"FCS3.1"):
        raise ValueError("invalid FCS header")
    start, end, first, last = (int(data[i : i + 8].strip() or 0) for i in range(10, 42, 8))
    if not 58 <= start < end < len(data) or end - start > 4 * MIB:
        raise ValueError("invalid TEXT bounds")
    text = data[start : end + 1].decode("latin1")
    delim = text[0]
    fields = text[1:].removesuffix(delim).split(delim)
    meta = {}
    i = 0
    while i < len(fields) - 1:
        key, val = fields[i : i + 2]
        i += 2
        while i + 1 < len(fields) and not fields[i]:
            val += delim + fields[i + 1]
            i += 2
        meta[key.strip().upper()] = val.strip()
    first = first or int(meta["$BEGINDATA"])
    last = last or int(meta["$ENDDATA"])
    total, count = int(meta["$TOT"]), int(meta["$PAR"])
    if not end < first <= last < len(data) or not 1 <= count <= 1024 or total <= 0:
        raise ValueError("invalid DATA bounds or event dimensions")
    if meta.get("$MODE", "L").upper() != "L":
        raise ValueError("expected list mode")
    order = meta["$BYTEORD"].replace(" ", "")
    endian = {"1,2": "<", "1,2,3,4": "<", "4,3,2,1": ">", "2,1": ">"}[order]
    kind = meta["$DATATYPE"].upper()
    types = {("F", 32): "f4", ("D", 64): "f8", ("I", 16): "u2", ("I", 32): "u4"}
    dtypes = [endian + types[kind, int(meta[f"$P{p}B"])] for p in range(1, count + 1)]
    stride = sum(np.dtype(t).itemsize for t in dtypes)
    raw = memoryview(data)[first : last + 1]
    if len(raw) != stride * total:
        raise ValueError("DATA length disagrees with event dimensions")
    sample = min(50000, total)
    if len(set(dtypes)) == 1:
        events = np.frombuffer(raw, dtypes[0], sample * count).reshape(sample, count).copy()
    else:
        table = np.frombuffer(raw, np.dtype([(str(i), t) for i, t in enumerate(dtypes)]), sample)
        events = np.column_stack([table[c] for c in table.dtype.names])
    return Tube(name, meta, events, hashlib.sha256(raw).hexdigest())


def fcs_hits(tubes):
    for x, y in combinations(tubes, 2):
        pair = {"tubes": [x.evidence, y.evidence]}
        if x.digest == y.digest:
            yield dict(pair, rule="identical_data")
            continue
        (a, c), (b, d) = x.interval, y.interval
        if not a or not b:
            continue
        serial = x.meta.get("$CYTSN", "").casefold()
        if (
            c
            and d
            and serial not in ("", "unknown", "n/a", "0", "none")
            and serial == y.meta.get("$CYTSN", "").casefold()
        ):
            overlap = (min(c, d) - max(a, b)).total_seconds()
            if overlap > 0:
                yield dict(pair, rule="overlapping_acquisition", overlap_seconds=overlap)
        dx, dy = x.day, y.day
        if dx and dy and dx[1] == dy[1] and dx[0] != dy[0]:
            delta = ((b - a) if dx[0] < dy[0] else (a - b)).total_seconds()
            if delta <= 600:
                yield dict(
                    pair,
                    rule="day_label_timing",
                    days=[dx[0], dy[0]],
                    elapsed_seconds=delta,
                    caveat="Collection days can differ from acquisition days for stored samples.",
                )
    unique = {}
    for tube in tubes:
        if tube.events.shape[1] >= 2:
            unique.setdefault(tube.digest, tube)
    arrays = {digest: t.events for digest, t in unique.items()}
    for i, j, a, b, n in matching_blocks(arrays, 500):
        x, y = unique[i], unique[j]
        yield {
            "rule": "shared_events",
            "tubes": [x.evidence, y.evidence],
            "first_events_1_based": [a + 1, b + 1],
            "events": n,
        }


def _load_checked(path):
    if not path or not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _append_checked(path, ids):
    if not path or not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for item in ids:
            fh.write(f"{item}\n")


def discover_pdb(limit, journals, min_year=1995, max_year=2026, exclude=(), risk_filter="none"):
    def term(attribute, operator, value):
        return {
            "type": "terminal",
            "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value},
        }

    nodes = [
        term("exptl.method", "exact_match", XRAY),
        term("rcsb_primary_citation.rcsb_journal_abbrev", "in", journals),
        term(
            "rcsb_primary_citation.year",
            "range",
            {"from": min_year, "to": max_year, "include_lower": True, "include_upper": True},
        ),
    ]
    if risk_filter == "high_risk":
        nodes.append(
            {
                "type": "group",
                "logical_operator": "or",
                "nodes": [
                    term("pdbx_vrpt_summary_geometry.clashscore", "greater_or_equal", 35),
                    term("pdbx_vrpt_summary_geometry.percent_ramachandran_outliers", "greater_or_equal", 6),
                ],
            }
        )
    query = {"type": "group", "logical_operator": "and", "nodes": nodes}
    excluded = set(exclude)
    yielded = 0
    start = 0
    while yielded < limit:
        options = {
            "paginate": {"start": start, "rows": 500},
            "sort": [{"sort_by": "rcsb_primary_citation.year", "direction": "desc"}],
        }
        payload = {"query": query, "return_type": "entry", "request_options": options}
        raw = fetch(SEARCH, params={"json": json.dumps(payload, separators=(",", ":"))})
        if not raw:
            break
        result = json.loads(raw)
        rows = result.get("result_set") or []
        if not rows:
            break
        for row in rows:
            ident = row["identifier"]
            if ident in excluded:
                continue
            excluded.add(ident)
            yield ident
            yielded += 1
            if yielded >= limit:
                break
        start += 500
        if start >= result.get("total_count", 0):
            break


def is_xray(entry):
    return {e["method"] for e in entry["exptl"]} == {XRAY}


def refinement_hits(entry):
    if not is_xray(entry):
        return
    for ref in entry.get("refine", []):
        if ref.get("pdbx_refine_id", XRAY) != XRAY:
            continue
        work, free = ref.get("ls_R_factor_R_work"), ref.get("ls_R_factor_R_free")
        if work is None or not 0 < work < 1:
            continue
        res = ref.get("ls_d_res_high") or next(
            iter(entry.get("rcsb_entry_info", {}).get("resolution_combined", [])), None
        )
        values = {"r_work": work, "r_free": free, "resolution_angstrom": res}
        if free is not None and 0 < free < 1:
            gap = round(free - work, 8)
            if work >= 0.12 and gap < -0.01:
                yield dict(values, rule="inverted_r_free", gap=gap)
            elif work >= 0.20 and res and res >= 2.2 and gap < 0.003:
                yield dict(values, rule="small_r_gap", gap=gap)
        for geo in entry.get("pdbx_vrpt_summary_geometry", []):
            clash, rama = geo.get("clashscore"), geo.get("percent_ramachandran_outliers")
            if work <= 0.16 and clash is not None and clash >= 50 and rama is not None and rama >= 10:
                yield dict(values, rule="geometry_outliers", clashscore=clash, ramachandran_outlier_percent=rama)


def protein_chains(lines):
    columns = {}
    chains = defaultdict(list)
    residues = defaultdict(dict)
    for line in lines:
        line = line.strip()
        if line.startswith("_atom_site."):
            columns[line.split()[0].split(".", 1)[1]] = len(columns)
        elif columns:
            if line.startswith(("#", "_", "loop_")):
                break
            if not line:
                continue
            fields = line.split()
            if len(fields) != len(columns):
                raise ValueError("unexpected atom_site row length")
            if fields[columns["type_symbol"]].upper() in {"D", "H", "T"}:
                continue
            residue = fields[columns["label_comp_id"]]
            if residue not in PROTEIN:
                continue
            chain = fields[columns["label_asym_id"]]
            seq = fields[columns["label_seq_id"]]
            if seq in (".", "?"):
                continue
            values = tuple(float(fields[columns[k]]) for k in ("B_iso_or_equiv", "Cartn_x", "Cartn_y", "Cartn_z"))
            chains[chain].append(values)
            residues[chain][seq] = residue
    if not columns:
        raise ValueError("missing atom_site loop")
    result = {}
    for chain, atoms in chains.items():
        matrix = np.array(atoms)
        if not np.isfinite(matrix).all():
            raise ValueError("non-finite atom data")
        result[chain] = (tuple(residues[chain].values()), matrix)
    return result


def constant_b(chains):
    if not chains:
        return
    factors = np.concatenate([matrix[:, 0] for _, matrix in chains.values()])
    value, count = Counter(factors.tolist()).most_common(1)[0]
    if count * 2 >= len(factors):
        yield {"rule": "constant_b_factor", "b_factor": value, "atoms": count, "protein_atoms": len(factors)}


def duplicate_chains(chains):
    for label, cols in (("shared_b_factors", 0), ("shared_coordinates", slice(1, 4))):
        arrays = {key: matrix[:, cols] for key, (_, matrix) in chains.items()}
        for left, right, a, b, n in matching_blocks(arrays, 32):
            s, t = chains[left][0], chains[right][0]
            if s == t or SequenceMatcher(None, s, t, autojunk=False).ratio() >= 0.35:
                continue
            yield {
                "rule": label,
                "chains": [left, right],
                "first_protein_atoms_1_based": [a + 1, b + 1],
                "atoms": n,
            }


def scan_pdb(args, stats):
    checked = _load_checked(args.checked_file)
    ids = args.ids or discover_pdb(
        args.limit,
        FLAGSHIPS if args.flagships_only else JOURNALS,
        min_year=args.min_year,
        max_year=args.max_year,
        exclude=checked,
        risk_filter=args.risk_filter,
    )
    chains, citations = {}, {}
    journals = Counter()
    years = Counter()
    processed = []
    for pdb in ids:
        stats["requested"] += 1
        processed.append(pdb)
        try:
            if not re.fullmatch("[0-9][A-Z0-9]{3}", pdb):
                raise ValueError("expected four-character PDB code")
            entry = json.loads(fetch(ENTRY.format(pdb)))
            if entry["rcsb_id"] != pdb:
                raise ValueError("entry identifier mismatch")
            if not is_xray(entry):
                stats["skipped_non_xray"] += 1
                continue
            citation = entry.get("rcsb_primary_citation", {})
            journal = citation.get("rcsb_journal_abbrev", "")
            year = citation.get("year")
            journals[journal] += 1
            years[str(year)] += 1
            citations[pdb] = {
                "pdb": pdb,
                "journal": journal,
                "year": year,
                "entry": ENTRY.format(pdb),
                "doi": citation.get("pdbx_database_id_DOI"),
                "pmid": citation.get("pdbx_database_id_PubMed"),
            }
            stats["xray_entries"] += 1
            stats["with_both_r_values"] += int(
                any(r.get("ls_R_factor_R_work") and r.get("ls_R_factor_R_free") for r in entry.get("refine", []))
            )
            stats["with_geometry"] += int(
                any(
                    g.get("clashscore") is not None and g.get("percent_ramachandran_outliers") is not None
                    for g in entry.get("pdbx_vrpt_summary_geometry", [])
                )
            )
            for hit in refinement_hits(entry):
                yield dict(hit, **citations[pdb])
            if args.metadata_only:
                continue
            data = fetch(CIF.format(pdb))
            with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as lines:
                parsed = protein_chains(lines)
            stats["cif_parsed"] += 1
            if parsed:
                stats["with_protein"] += 1
                stats["protein_atoms"] += sum(len(m) for _, m in parsed.values())
                chains.update({(pdb, chain): val for chain, val in parsed.items()})
                for hit in constant_b(parsed):
                    yield dict(hit, **citations[pdb], coordinates=CIF.format(pdb))
        except (requests.RequestException, ValueError, KeyError, OSError, EOFError) as exc:
            failed(stats, pdb, exc)
    for hit in duplicate_chains(chains):
        left, right = hit["chains"]
        yield dict(
            hit,
            **citations[right[0]],
            compared_with=citations[left[0]],
            coordinates=[CIF.format(x[0]) for x in (left, right)],
        )
    stats["journals"] = dict(journals)
    stats["years"] = dict(years)
    stats["distinct_dois"] = len({c["doi"] for c in citations.values() if c["doi"]})
    _append_checked(args.checked_file, processed)


def repositories(text):
    for record in sorted(set(re.findall(r"(?i)zenodo(?:\.org/(?:api/)?records?/|\.)(\d+)", text))):
        yield "zenodo", record
    for record in sorted(set(re.findall(r"\bFR-FCM-Z[A-Z0-9]{3}\b", text.upper()))):
        yield "flowrepository", record


def repository_files(repo, record):
    if repo == "zenodo":
        base = f"https://zenodo.org/api/records/{record}"
        for item in json.loads(fetch(base))["files"]:
            key = item["key"]
            if key.lower().endswith(".fcs"):
                yield key, f"{base}/files/{quote(key, safe='')}/content"
        return
    client = get_env("FLOWREPOSITORY_CLIENT_ID")
    base = "https://flowrepository.org"
    if client:
        data = fetch(f"{base}/list/{record}", params={"client": client})
        root = etree.fromstring(data, parser=etree.XMLParser(resolve_entities=False, no_network=True))
        entries = [(f.findtext("{*}file-name"), " ".join(f.itertext())) for f in root.iter("{*}fcs-file")]
    else:
        root = etree.HTML(bytes(fetch(f"{base}/id/{record}")))
        if root is None:
            raise ValueError("empty FlowRepository response")
        entries = [(" ".join(a.itertext()), a.get("href")) for a in root.xpath("//a[@href]")]
    files = {}
    for label, text in entries:
        link = re.search(r"/experiments/\d+/fcs_files/(\d+)/download", text)
        if link:
            name = (label or "").strip()
            files[link[0]] = name if name.lower().endswith(".fcs") else f"{link[1]}.fcs"
    if not files:
        raise ValueError("no FlowRepository file links found, check FLOWREPOSITORY_CLIENT_ID")
    for path, name in files.items():
        yield name, base + path


def candidate_papers(limit, exclude=()):
    params = {
        "query": '(BODY:"FlowRepository" OR (BODY:"fcs files" AND BODY:"zenodo")) AND IN_EPMC:Y',
        "pageSize": 1000,
        "format": "json",
        "resultType": "idlist",
    }
    search = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    result = json.loads(fetch(search, params=params))
    excluded = set(exclude)
    ids = [
        row["pmcid"]
        for row in result["resultList"]["result"]
        if row.get("pmcid") and row["pmcid"] not in excluded
    ]
    with connect() as db:
        return db.execute(
            """
            SELECT pmcid, source_urls, s3_key FROM grade_s_candidates
            WHERE pmcid=ANY(%s) AND NOT is_private AND predicted_grade IN ('S','A')
            ORDER BY priority_score DESC, citations DESC, pmcid LIMIT %s
            """,
            (ids, limit),
        ).fetchall()


def scan_tubes(files, stats, paper_id, dataset):
    tubes = []
    for name, source in files:
        try:
            data = source.read_bytes() if isinstance(source, Path) else fetch(source, 256 * MIB)
            tubes.append(parse_fcs(data, name))
            del data
            stats["files_parsed"] += 1
        except (OSError, ValueError, KeyError, requests.RequestException) as exc:
            failed(stats, name, exc)
    for hit in fcs_hits(tubes):
        yield dict(hit, paper_id=paper_id, dataset=dataset)


def scan_fcs(args, stats):
    if args.directory:
        files = [
            (str(p.relative_to(args.directory)), p)
            for p in sorted(args.directory.rglob("*"))
            if p.is_file() and p.suffix.lower() == ".fcs"
        ]
        if not files:
            raise ValueError("no FCS files found")
        stats["datasets_with_fcs"] += 1
        yield from scan_tubes(files, stats, args.pmcid, args.directory.resolve().name)
        return
    processed = []
    for paper in candidate_papers(args.limit, _load_checked(args.checked_file)):
        stats["papers"] += 1
        pmcid, key = paper["pmcid"], paper["s3_key"]
        processed.append(pmcid)
        text = json.dumps(paper["source_urls"])
        url = (
            f"https://pmc-oa-opendata.s3.amazonaws.com/{quote(key)}"
            if key and key.endswith((".xml", ".nxml"))
            else f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
        )
        try:
            text += "\n" + fetch(url).decode("utf-8", errors="replace")
        except (ValueError, requests.RequestException) as exc:
            failed(stats, pmcid, exc)
        for repo, record in repositories(text):
            stats["repositories"] += 1
            dataset = f"{repo}/{record}"
            print(json.dumps({"paper_id": pmcid, "dataset": dataset}), flush=True)
            try:
                files = sorted(repository_files(repo, record))
                if files:
                    stats["datasets_with_fcs"] += 1
                    print(json.dumps({"paper_id": pmcid, "dataset": dataset, "files": len(files)}))
                    yield from scan_tubes(files, stats, pmcid, dataset)
            except (requests.RequestException, ValueError, KeyError, etree.XMLSyntaxError) as exc:
                failed(stats, dataset, exc)
    _append_checked(args.checked_file, processed)


def paper_for_entry(db, hit):
    row = db.execute(
        """
        SELECT pmcid FROM grade_s_candidates
        WHERE NOT is_private AND ((doi IS NOT NULL AND doi <> '' AND lower(doi) = lower(%s)) OR pmid = %s)
        UNION SELECT pmcid FROM papers WHERE lower(doi) = lower(%s)
        ORDER BY pmcid LIMIT 1
    """,
        (hit["doi"], str(hit["pmid"] or "") or None, hit["doi"]),
    ).fetchone()
    return row["pmcid"] if row else None


def enqueue(scanner, hits, stats):
    inserted = {}
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(99001)")
        next_id = db.execute("SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits").fetchone()["id"]
        for hit in hits:
            paper = hit.get("paper_id") or paper_for_entry(db, hit)
            if not paper:
                stats["unmapped_hits"] += 1
                continue
            fingerprint = hashlib.sha256(json.dumps(hit, sort_keys=True).encode()).hexdigest()
            if db.execute(
                """
                SELECT 1 FROM scanner_hits WHERE paper_id=%s AND scanner_name=%s
                AND evidence_json ? 'fingerprint' AND evidence_json->>'fingerprint'=%s
            """,
                (paper, scanner, fingerprint),
            ).fetchone():
                stats["already_queued"] += 1
                continue
            evidence = {"rule": hit["rule"], "fingerprint": fingerprint, "evidence": hit}
            summary = f"{hit.get('pdb') or hit['dataset']} — {hit['rule'].replace('_', ' ')}"
            score = 0.65 if hit["rule"] == "day_label_timing" else 0.95
            db.execute(
                """
                INSERT INTO scanner_hits (id,paper_id,scanner_name,score,status,summary,evidence_json)
                VALUES (%s,%s,%s,%s,'new',%s,%s)
            """,
                (next_id, paper, scanner, score, summary, Jsonb(evidence)),
            )
            inserted[next_id] = (paper, json.loads(json.dumps(evidence)))
            next_id += 1
    if inserted:
        with connect() as db:
            rows = db.execute(
                """
                SELECT id,paper_id,evidence_json FROM scanner_hits WHERE scanner_name=%s AND id=ANY(%s)
            """,
                (scanner, list(inserted)),
            ).fetchall()
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_db_invariants.py"), "--strict"],
            check=False,
            stdout=sys.stderr,
        )
        if {r["id"]: (r["paper_id"], r["evidence_json"]) for r in rows} != inserted:
            raise RuntimeError("scanner hit readback mismatch")
    stats["enqueued"] = len(inserted)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fcs = commands.add_parser("fcs")
    fcs.add_argument(
        "directory", nargs="?", type=Path, help="scan one local dataset instead of searching Postgres"
    )
    fcs.add_argument("--pmcid", help="paper for a local dataset, required to enqueue")
    pdb = commands.add_parser("pdb")
    pdb.add_argument(
        "--ids", type=str.upper, nargs="+", help="explicit PDB codes instead of recent journal search"
    )
    pdb.add_argument("--flagships-only", action="store_true", help="restrict search to Nature, Science and Cell")
    pdb.add_argument("--metadata-only", action="store_true", help="skip mmCIF downloads")
    pdb.add_argument("--min-year", type=int, default=1995, help="earliest primary citation year")
    pdb.add_argument("--max-year", type=int, default=2026, help="latest primary citation year")
    pdb.add_argument(
        "--risk-filter",
        choices=("none", "high_risk"),
        default="none",
        help="restrict RCSB search to anomalous geometry outliers",
    )
    for command in (fcs, pdb):
        command.add_argument("--limit", type=int, default=25, help="maximum papers or PDB entries to discover")
        command.add_argument("--checked-file", type=Path, help="persist checked IDs to skip on future runs")
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="report only (default)")
        mode.add_argument("--enqueue", action="store_true", help="write new hits to the scanner review queue")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.command == "fcs":
        if args.pmcid and (not args.directory or not re.fullmatch("PMC[0-9]+", args.pmcid)):
            parser.error("--pmcid requires a local directory and a PMC accession")
        if args.enqueue and args.directory and not args.pmcid:
            parser.error("local enqueue requires --pmcid")
    stats = Counter(errors=0)
    if args.command == "fcs":
        stats.update(files_parsed=0, datasets_with_fcs=0, repositories=0)
    hits = list((scan_fcs if args.command == "fcs" else scan_pdb)(args, stats))
    scanner = SCANNERS[args.command]
    for hit in hits:
        print(json.dumps({"scanner": scanner, **hit}, allow_nan=False))
    if args.enqueue and hits:
        enqueue(scanner, hits, stats)
    print(json.dumps({"scanner": scanner, "dry_run": not args.enqueue, "hits": len(hits), **stats}))
    return int(stats["errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())
