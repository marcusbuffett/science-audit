from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import ipaddress
import json
import math
import operator
import re
import socket
import stat
import subprocess
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import chain, combinations, islice, pairwise, zip_longest
from pathlib import Path, PurePosixPath
from threading import local as thread_local
from urllib.parse import quote, unquote, urljoin, urlsplit

import numpy as np
import requests
from defusedxml import ElementTree as ET
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.formula.translate import Translator, TranslatorError
from openpyxl.utils import column_index_from_string, get_column_letter
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_db
from scripts.audit_linked_code_repos import RINDEX, RMEAN, RVAR, r_statements

SCANNER = "batch_v18/social_science_replication_forensics"
MAX_FILE = 8 << 20
MAX_PACKAGE = 50 << 20
MAX_FILES = 60
TABLES = {".csv", ".tsv", ".xlsx", ".dta", ".sav"}
SCRIPTS = {".r", ".rmd", ".do", ".ado"}
FORMULA = "xlsx_calcchain_sort_tampering"
STATA = "stata_do_critical_bug"
R_BUG = "r_replication_code_bugs"
TIMING = "qualtrics_timestamp_id_inversion"


@dataclass
class Report:
    counts: Counter = field(
        default_factory=lambda: Counter(
            packages_discovered=0,
            files_fetched=0,
            datasets_parsed=0,
            scripts_parsed=0,
            hits=0,
            errors=0,
        )
    )
    hits: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def error(self, context, exc):
        self.counts["errors"] += 1
        status = getattr(getattr(exc, "response", None), "status_code", None)
        self.errors.append(f"{context}: {type(exc).__name__} {status or ''}".strip())

    def emit(self, detector, kind, **evidence):
        self.hits.append(dict(detector=detector, kind=kind, **evidence))
        self.counts["hits"] += 1


def key(x):
    return re.sub(r"[^a-z0-9]", "", x.lower())


IDS = (
    "prolificpid",
    "workerid",
    "mturkid",
    "participantid",
    "participant",
    "subjectid",
    "subject",
    "respondentid",
    "respondent",
    "pid",
    "id",
    "responseid",
    "userid",
    "unitid",
    "caseid",
    "recordid",
    "studentid",
    "personid",
    "subjid",
    "subj",
    "participantnumber",
    "participantno",
)
PANEL = {"wave", "time", "round", "session", "trial", "period", "visit"}
DATES = ("startdate", "recordeddate", "enddate")
META = (
    set(IDS)
    | PANEL
    | set(DATES)
    | {
        "ipaddress",
        "status",
        "progress",
        "duration",
        "durationinseconds",
        "finished",
        "recipientlastname",
        "recipientfirstname",
        "recipientemail",
        "externalreference",
        "locationlatitude",
        "locationlongitude",
        "distributionchannel",
        "userlanguage",
        "index",
        "row",
        "year",
        "date",
        "timestamp",
        "email",
        "name",
        "starttime",
        "endtime",
        "submissionid",
        "assignmentid",
        "studyid",
        "sessionid",
    }
)


def value(x):
    s = str(x).strip() if x is not None else ""
    return (
        ""
        if s.lower() in {"", "na", "nan", "null", "n/a", "<na>", "."}
        or re.fullmatch(r"\.[a-z]", s)
        else s
    )


def number(s):
    try:
        n = float(s)
        if math.isfinite(n):
            return n
    except (ValueError, TypeError):
        pass


def duplicates(cols, rows, emit):
    ident = next(
        (cols[k] for k in IDS if k in cols and sum(map(bool, cols[k])) >= 30), None
    )
    if not ident:
        return
    responses = [
        v
        for k, v in cols.items()
        if k not in META and not k.endswith("id") and len(set(v) - {""}) >= 2
    ]
    if len(responses) < 8 or sum(len(set(v) - {""}) >= 4 for v in responses) < 4:
        return
    unique = Counter(ident)
    panels = [cols[k] for k in sorted(PANEL & cols.keys())]
    buckets = defaultdict(list)
    pairs, matched = [], set()
    blocks = len(responses) // 20 + 1
    comparisons = 0
    for i, a in enumerate(zip(*responses)):
        if (
            not ident[i]
            or unique[ident[i]] != 1
            or len(set(a) - {""}) < 4
            or len(a) - a.count("") < 8
        ):
            continue
        seen = set()
        for b in range(blocks):
            group = (b, tuple(v[i] for v in panels), a[b::blocks])
            bucket = buckets[group]
            for j in bucket:
                if j in seen:
                    continue
                seen.add(j)
                comparisons += 1
                if comparisons * len(a) > 20_000_000:
                    return
                same = [x for x, v in zip(a, responses) if x and x == v[j]]
                total = sum(bool(x or v[j]) for x, v in zip(a, responses))
                if (
                    len(same) >= 8
                    and len(set(same)) >= 4
                    and len(same) * 20 >= 19 * total
                ):
                    matched.update((i, j))
                    if len(matched) > 0.4 * len(rows):
                        return
                    if len(pairs) < 10:
                        pairs.append(
                            {
                                "rows": [rows[j], rows[i]],
                                "matches": len(same),
                                "compared": total,
                            }
                        )
            bucket.append(i)
    if pairs:
        emit(
            "survey_duplicate_participant_rows",
            "distinct_ids_matching_responses",
            pairs=pairs,
            affected=len(matched),
            total=len(rows),
        )


def timestamp(s):
    if not re.search(r"\d{1,2}:\d{2}:\d{2}", s):
        return
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%Y/%m/%d %H:%M:%S"):
            try:
                d = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        else:
            return
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp()


def timing(cols, rows, emit):
    times = {k: list(map(timestamp, cols[k])) for k in DATES if k in cols}
    if not times:
        return
    for name in IDS:
        if name not in cols:
            continue
        ids = [
            (int(x.split(".")[0]), i)
            for i, x in enumerate(cols[name])
            if re.fullmatch(r"\d{1,18}(?:\.0+)?", x)
        ]
        ids.sort()
        if (
            len(ids) >= max(40, 0.9 * len(rows))
            and len({x for x, _ in ids}) == len(ids)
            and sum(y == x + 1 for (x, _), (y, _) in pairwise(ids))
            >= 0.9 * (len(ids) - 1)
        ):
            break
    else:
        return
    if "responseid" in cols and {"startdate", "enddate"} <= times.keys():
        groups = defaultdict(dict)
        for _, i in ids:
            a, b = times["startdate"][i], times["enddate"][i]
            if (
                a is not None
                and b is not None
                and b - a >= 10
                and cols["responseid"][i]
            ):
                groups[a, b][cols["responseid"][i]] = rows[i]
        for (a, b), g in groups.items():
            if len(g) >= 5:
                emit(
                    TIMING,
                    "timestamp_collision",
                    rows=list(g.values())[:30],
                    count=len(g),
                    start=a,
                    end=b,
                )
    for k, t in times.items():
        ordered = [(t[i], x, i) for x, i in ids if t[i] is not None]
        if len(ordered) < 40:
            continue
        by_time = sorted(ordered)
        if sum(a[1] < b[1] for a, b in pairwise(by_time)) < 0.9 * (len(ordered) - 1):
            continue
        late = []
        high = -math.inf
        for ts, _, i in ordered:
            if high - ts > 3600:
                late.append(rows[i])
            high = max(high, ts)
        if max(5, 0.05 * len(ordered)) <= len(late) <= 0.2 * len(ordered):
            emit(
                TIMING,
                "chronological_inversion",
                column=k,
                id_column=name,
                rows=late[:30],
                affected=len(late),
                total=len(ordered),
            )
            break


DERIVED = re.compile(
    r"\b(?:id|index|year|date|time|age|rank|z|zscore|standardized|scaled|norm(?:alized)?|log|ln|raw|sum|total|average|mean|sd|std|se|sem|median|var|variance|min|max|pct|percent|score|kg|lb|lbs|cm|mm|ft|inches|usd|eur|seconds?|minutes?|hours?|ms|sec|mins?|fahrenheit|celsius|reproduced|replicated|recovered|rerun|original|published|publicado|submitted|matlab|stata|audit|expected|predicted|fitted)\b",
    re.IGNORECASE,
)


def clones(cols, names, emit):
    vectors = {}
    for k, v in cols.items():
        header = re.sub(r"([a-z])([A-Z])", r"\1 \2", names[k]).replace("_", " ")
        if (
            k in META
            or not re.search("[a-z]", k)
            or k.endswith("id")
            or DERIVED.search(header)
        ):
            continue
        a = np.array([number(x) for x in v], dtype=float)
        valid = a[np.isfinite(a)]
        if (
            len(valid) < max(12, 0.9 * len(a))
            or len(set(valid)) < 10
            or not (np.any(np.diff(valid) > 0) and np.any(np.diff(valid) < 0))
        ):
            continue
        vectors[k] = a
    if len(vectors) > 400:
        return
    for left, right in combinations(vectors, 2):
        if min(len(left), len(right)) >= 4 and (
            left.startswith(right)
            or right.startswith(left)
            or left.endswith(right)
            or right.endswith(left)
        ):
            continue
        x, y = vectors[left], vectors[right]
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            continue
        mask = np.isfinite(x)
        x, y = x[mask], y[mask]
        def _is_normalized(arr: np.ndarray) -> bool:
            m, s = float(arr.mean()), float(arr.std(ddof=1))
            mn, mx = float(arr.min()), float(arr.max())
            return (
                abs(m) < 1e-3
                or (abs(m) < 1e-2 and abs(s - 1.0) < 2e-2)
                or (abs(mn) < 1e-3 and abs(mx - 1.0) < 1e-3)
            )
        if _is_normalized(x) != _is_normalized(y):
            continue
        with np.errstate(all="ignore"):
            dx, dy = x - x.mean(), y - y.mean()
            r = float(np.dot(dx, dy) / (np.linalg.norm(dx) * np.linalg.norm(dy)))
            slope = float(np.dot(dx, dy) / np.dot(dx, dx))
            offset = float(y.mean() - slope * x.mean())
        if r >= 0.999999 and math.isfinite(slope) and math.isfinite(offset):
            emit(
                "replication_numeric_clone_or_midpoint",
                "affine_columns",
                columns=[names[left], names[right]],
                n=len(x),
                correlation=min(r, 1.0),
                slope=slope,
                offset=offset,
            )


def table(records, emit):
    records = iter(records)
    header = next(records, None)
    if not header:
        return set()
    names = {}
    cols = {}
    for idx, label in enumerate(header):
        label = value(label)
        k = key(label)
        if k and k not in names:
            names[k] = label
            cols[k] = idx
    if not cols:
        return set()
    rows = []
    data = {k: [] for k in cols}
    for i, row in enumerate(records, 2):
        if not any(value(x) for x in row) or (
            i <= 3
            and "responseid" in cols
            and any("ImportId" in str(c) or str(c) == "Response ID" for c in row)
        ):
            continue
        if len(rows) * len(cols) > 2_000_000:
            raise ValueError("table too large")
        rows.append(i)
        for k, j in cols.items():
            data[k].append(value(row[j]) if j < len(row) else "")
    if len(rows) >= 30:
        duplicates(data, rows, emit)
    if len(rows) >= 40:
        timing(data, rows, emit)
    if len(rows) >= 12:
        clones(data, names, emit)
    return {names[k] for k, v in data.items() if "" in v and any(v)}


CELL = re.compile(r"([A-Z]{1,3})([1-9]\d{0,6})")
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(formula, cells):
    def evaluate(node):
        if isinstance(node, ast.Name) and CELL.fullmatch(node.id):
            return float(cells[node.id])
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            values = [evaluate(a) for a in node.args]
            if node.func.id == "SUM":
                return sum(values)
            if node.func.id == "AVERAGE":
                return sum(values) / len(values)
        raise ValueError()

    def span(m):
        l, r = map(column_index_from_string, (m[1], m[3]))
        if m[2] != m[4] or not 0 <= r - l < 100:
            raise ValueError()
        return ",".join(get_column_letter(i) + m[2] for i in range(l, r + 1))

    if len(formula) > 512:
        raise ValueError()
    expr = re.sub(
        CELL.pattern + ":" + CELL.pattern,
        span,
        formula.lstrip("=").replace("$", "").upper(),
    )
    return evaluate(ast.parse(expr, mode="eval").body)


def displaced(order):
    if len(order) < 30 or len(set(order)) != len(order):
        return
    for direction in (1, -1):
        seq = [x * direction for x in order]
        breaks = [i for i in range(1, len(seq)) if seq[i] < seq[i - 1]]
        if len(breaks) != 1:
            continue
        p = breaks[0]
        left = next(i for i in range(p) if seq[i] > seq[p])
        right = next((i for i in range(p, len(seq)) if seq[i] > seq[p - 1]), len(seq))
        if seq[right - 1] >= seq[left]:
            continue
        block = min((order[left:p], order[p:right]), key=len)
        if 5 <= len(block) < 0.35 * len(seq) and abs(block[-1] - block[0]) <= 1.5 * len(
            block
        ):
            return block


def formula_column(col, formulas, cells, order, emit):
    chain = [i for i in order if i in formulas]
    if len(chain) == len(formulas) and (block := displaced(chain)):
        emit(
            FORMULA,
            "calcchain_block_inversion",
            column=col,
            formula_count=len(chain),
            block=block[:30],
            size=len(block),
            first=chain[0],
            last=chain[-1],
        )
    if len(formulas) < 25:
        return
    first, last = min(formulas), max(formulas)
    n = last - first + 1
    if len(formulas) < 0.8 * n or n - len(formulas) < 3:
        return
    constants = {
        i: number(cells.get(f"{col}{i}"))
        for i in range(first, last + 1)
        if i not in formulas
    }
    constants = {i: v for i, v in constants.items() if v is not None}
    if not max(3, 0.03 * n) <= len(constants) <= 0.25 * n:
        return
    patterns = Counter()
    for i, f in formulas.items():
        if f and len(f) <= 512:
            try:
                patterns[
                    Translator("=" + f, origin=f"{col}{i}").translate_formula(
                        f"{col}{last}"
                    )
                ] += 1
            except (TokenizerError, TranslatorError, ValueError, IndexError):
                return
    if not patterns:
        return
    pattern, count = patterns.most_common(1)[0]
    if count < max(25, 0.8 * n):
        return
    mismatches = []
    for i, x in constants.items():
        expr = Translator(pattern, origin=f"{col}{last}").translate_formula(f"{col}{i}")
        try:
            expected = calculate(expr, cells)
        except (SyntaxError, KeyError, ValueError, ArithmeticError, TypeError):
            continue
        if math.isfinite(expected) and not math.isclose(
            x, expected, rel_tol=1e-4, abs_tol=1e-6
        ):
            mismatches.append(
                {"row": i, "actual": x, "expected": expected, "formula": expr}
            )
    if len(mismatches) >= max(3, 0.03 * n):
        emit(
            FORMULA,
            "hardcoded_override",
            column=col,
            examples=mismatches[:10],
            overrides=len(mismatches),
            pattern_count=count,
            rows=n,
        )


def allowed(info):
    path = PurePosixPath(info.filename.replace("\\", "/"))
    return (
        not info.flag_bits & 1
        and not path.is_absolute()
        and ".." not in path.parts
        and not stat.S_ISLNK(info.external_attr >> 16)
        and 0 < info.file_size <= MAX_FILE
        and info.file_size <= 200 * info.compress_size
        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    )


def workbook(raw, emit):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if (
            len(z.infolist()) > 2000
            or sum(x.file_size for x in z.infolist()) > MAX_PACKAGE
        ):
            raise LimitExceeded()

        def xml(path):
            if z.getinfo(path).file_size > MAX_FILE:
                raise LimitExceeded()
            if not allowed(z.getinfo(path)):
                raise ValueError("unsafe workbook part")
            return z.open(path)

        def root(path):
            return ET.parse(xml(path)).getroot()

        def elements(path, tag):
            for _, el in ET.iterparse(xml(path)):
                if el.tag.endswith("}" + tag):
                    yield el
                    el.clear()

        fonts = []
        if "xl/styles.xml" in z.namelist():
            styles = root("xl/styles.xml")
            families = [
                e.get("val", "").casefold()
                if (e := f.find("{*}name")) is not None
                else ""
                for f in styles.findall("{*}fonts/{*}font")
            ]
            fonts = [
                families[int(x.get("fontId", "0"))]
                if int(x.get("fontId", "0")) < len(families)
                else ""
                for x in styles.findall("{*}cellXfs/{*}xf")
            ]
        chains = defaultdict(list)
        if "xl/calcChain.xml" in z.namelist():
            sid = "1"
            for cell in elements("xl/calcChain.xml", "c"):
                sid = cell.get("i", sid)
                if m := CELL.fullmatch(cell.get("r", "")):
                    chains[sid, m[1]].append(int(m[2]))
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = [
                "".join(el.itertext()) for el in elements("xl/sharedStrings.xml", "si")
            ]
        rels = {
            e.get("Id"): e.get("Target", "") for e in root("xl/_rels/workbook.xml.rels")
        }
        missing = set()
        for sheet in root("xl/workbook.xml").findall("{*}sheets/{*}sheet"):
            sid = sheet.get("sheetId")
            target = rels.get(
                next((v for k, v in sheet.items() if k.endswith("}id")), None), ""
            )
            path = urljoin("xl/workbook.xml", target).lstrip("/")
            if not re.fullmatch(r"xl/worksheets/sheet\d+\.xml", path):
                continue

            sheet_title = sheet.get("name")

            def report(*args, sheet_name=sheet_title, **kwargs):
                emit(*args, sheet=sheet_name, **kwargs)

            cells, rows, patterns = {}, defaultdict(dict), defaultdict(dict)
            styled = defaultdict(dict)
            shared = {}
            for c in elements(path, "c"):
                addr = c.get("r", "")
                if not (m := CELL.fullmatch(addr)):
                    continue
                col, i = m[1], int(m[2])
                f = c.find("{*}f")
                if f is not None:
                    formula = f.text
                    if f.get("t") == "shared":
                        idx = f.get("si")
                        if formula:
                            shared[idx] = Translator("=" + formula, origin=addr)
                        elif idx in shared:
                            formula = shared[idx].translate_formula(addr)[1:]
                    patterns[col][i] = formula
                v = c.findtext("{*}v")
                kind = c.get("t", "n")
                if kind == "s" and v:
                    v = strings[int(v)]
                elif kind == "inlineStr":
                    v = "".join(c.itertext())
                if not v:
                    continue
                rows[i][column_index_from_string(col) - 1] = v
                if kind == "n" and number(v) is not None:
                    cells[addr] = v
                    style = int(c.get("s", "0"))
                    if f is None and 0 <= style < len(fonts):
                        styled[col][i] = fonts[style]
            for col, formulas in patterns.items():
                formula_column(col, formulas, cells, chains[sid, col], report)
            if not rows:
                continue
            lo, hi = min(rows) + 2, max(rows) - 2
            for col, by_row in styled.items():
                body = [i for i in by_row if lo <= i <= hi]
                if len(body) < 30 or max(body) - min(body) + 1 != len(body):
                    continue
                counts = Counter(by_row[i] for i in body)
                if (
                    "" in counts
                    or len(counts) < 2
                    or max(counts.values()) < 0.75 * len(body)
                ):
                    continue
                for family, n in counts.most_common()[1:]:
                    if 5 <= n <= 0.25 * len(body):
                        report(
                            "xlsx_mixed_font_in_data_column",
                            "mixed_font",
                            column=col,
                            fonts=dict(counts),
                            minority=family,
                            rows=[i for i in body if by_row[i] == family][:30],
                        )
            width = max(rows[min(rows)]) + 1
            if width * max(rows) <= 2_000_000:
                missing.update(
                    table(
                        (
                            [rows.get(i, {}).get(j, "") for j in range(width)]
                            for i in range(min(rows), max(rows) + 1)
                        ),
                        report,
                    )
                )
        return missing


STATA_TOKEN = re.compile(
    r'"(?:[^"\n]|"")*"|/\*[\s\S]*?(?:\*/|\Z)|^[ \t]*\*.*|///.*\n|//.*', re.MULTILINE
)
VAR = r"[a-zA-Z_]\w*"
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
LITERAL = rf'(?:{NUM}|"\d+")'


def stata(source, missing, emit):
    strings = {}

    def mask(m):
        if m[0].startswith('"'):
            if len(m[0]) <= 2:
                return '""'
            return '"' + str(strings.setdefault(m[0], len(strings))) + '"'
        return " " if m[0].startswith("///") else " " + "\n" * m[0].count("\n")

    code = STATA_TOKEN.sub(mask, source)
    known = dict(missing)
    for lineno, line in enumerate(code.splitlines(), 1):
        line = (
            re.sub(r"^\s*(?:(?:quietly|qui|capture|cap|noisily|noi)\s+)*", "", line)
            .strip()
            .rstrip(";")
        )
        if re.match(r"merge\s+m:m\s+", line):
            emit(STATA, "stata_merge_mm", line=lineno)
        if m := re.match(rf"replace\s+({VAR})\s*=\s*\.[a-z]?(?:\s+if\b|$)", line):
            known[m[1]] = lineno
        if m := re.match(r"mvdecode\s+([\w\s]+),", line):
            known.update(dict.fromkeys(m[1].split(), lineno))
        if m := re.match(
            rf"(?:gen(?:erate)?|egen)\s+(?:(?:byte|int|long|float|double|str\d+)\s+)?({VAR})\s*=",
            line,
        ):
            known.pop(m[1], None)
        if not re.match(r"(?:gen(?:erate)?|egen|replace|drop|keep)\s", line):
            continue
        parts = re.split(r"\s+if\s+", line, maxsplit=1)
        if len(parts) != 2:
            continue
        condition = parts[1].strip()
        if parts[0] == "drop":
            ids = []
            if m := re.fullmatch(
                rf"inlist\(\s*({VAR})\s*,\s*((?:{LITERAL}\s*,\s*)+{LITERAL})\s*\)",
                condition,
            ):
                ids = [(m[1], s.strip()) for s in m[2].split(",")]
            else:
                for part in condition.split("|"):
                    m = re.fullmatch(
                        rf"\s*\(?\s*({VAR})\s*==\s*({LITERAL})\s*\)?\s*", part
                    )
                    if not m:
                        ids = []
                        break
                    ids.append(m.groups())
            if ids and len({x for x, _ in ids}) == 1:
                var = ids[0][0]
                n = len({v if v.startswith('"') else float(v) for _, v in ids})
                if n >= 3 and (
                    key(var) in IDS or re.search(r"(?:_id|ID|_code|_pid)$", var)
                ):
                    emit(
                        STATA,
                        "stata_hardcoded_id_drops",
                        line=lineno,
                        variable=var,
                        count=n,
                    )
        if re.search(r"\binrange\s*\(", condition):
            continue
        for m in re.finditer(
            rf"(?<![\w.])({VAR})\s*>=?\s*{NUM}(?=\s*(?:[&|)]|$))", condition
        ):
            var = m[1]
            if var not in known:
                continue
            guard = rf"(?:[!~]\s*missing\s*\([^)]*\b{var}\b|\b{var}\s*(?:<|!=|~=)\s*\.(?!\w)|\bmissing\s*\(\s*{var}\s*\)\s*==\s*0)"
            if not re.search(guard, condition):
                emit(
                    STATA,
                    "stata_missing_value_gt_trap",
                    line=lineno,
                    variable=var,
                    missing_evidence=known[var],
                )


def r_code(source, ext, emit):
    models = {}
    for first, last, code in r_statements(source, ext):
        for m in RMEAN.finditer(code):
            args = [
                a.strip()
                for a in RINDEX.sub("[col]", m[1]).split(",")
                if not re.match(r"\s*(na\.rm|trim)\s*=", a)
            ]
            if (
                len(args) >= 3
                and all(re.fullmatch(RVAR, a) for a in args)
                and not any(
                    re.fullmatch(
                        r"T|F|TRUE|FALSE|NA|NULL|.*trim.*|na\.rm", a, re.IGNORECASE
                    )
                    for a in args[1:]
                )
            ):
                emit(R_BUG, "r_mean_varargs_missing_c", line=first, arguments=len(args))
        if re.search(r"\bfunction\s*\(", code):
            models.clear()
        for m in re.finditer(
            r"(?:(?P<name>[\w.]+)\s*(?:<-|=(?!=))\s*)?(?:stats::)?\blm\s*\([^~;]*~([^,;)]+)",
            code,
        ):
            name = m["name"] or ""
            models.pop(name, None)
            rhs = re.sub(r"\s+", "", m[2])
            if re.search(r"(?:^|\+)0\+|(?:^|[^0-9.])-1(?:$|\+)", rhs) and not re.search(
                r"\+1(?:$|\+)", rhs
            ):
                models[name] = (first, last)
        if re.search(r"(?<![\w.])r\.squared\b", code):
            for name, (line, end) in list(models.items()):
                if first - end > 20 or (not name and first != line):
                    continue
                ref = re.search(
                    r"(?:summary\(\s*([\w.]+)\s*\)|([\w.]+))\s*\$r\.squared\b", code
                )
                if ref and name not in ref.groups():
                    continue
                emit(
                    R_BUG,
                    "r_uncentered_r2_through_origin",
                    line=line,
                    r_squared_line=first,
                )
                del models[name]
                break


class LimitExceeded(ValueError):
    pass


INPUT_ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    ArithmeticError,
    RuntimeError,
    AttributeError,
    csv.Error,
    zipfile.BadZipFile,
    ET.ParseError,
    zlib.error,
    TranslatorError,
    TokenizerError,
)


@dataclass
class Budget:
    remaining: int = MAX_PACKAGE


HTTP = thread_local()


def fetch(url, params=None, budget=None):
    if not hasattr(HTTP, "session"):
        HTTP.session = requests.Session()
    if budget and budget.remaining <= 0:
        raise LimitExceeded()
    for _ in range(6):
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.port not in (None, 443)
            or not all(
                ipaddress.ip_address(a[4][0]).is_global
                for a in socket.getaddrinfo(parsed.hostname, 443)
            )
        ):
            raise ValueError("non-public URL")
        with HTTP.session.get(
            url,
            params=params,
            stream=True,
            allow_redirects=False,
            timeout=(8, 25),
            headers={
                "User-Agent": "AuditScience/1.0 (+https://audit.science)",
                "Accept-Encoding": "identity",
            },
        ) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["Location"])
                params = None
                continue
            r.raise_for_status()
            maximum = min(MAX_FILE, budget.remaining) if budget else MAX_FILE
            if int(r.headers.get("Content-Length", 0)) > maximum:
                raise LimitExceeded()
            data = bytearray()
            for chunk in r.iter_content(65536):
                if budget:
                    budget.remaining -= len(chunk)
                if len(data) + len(chunk) > maximum:
                    raise LimitExceeded()
                data.extend(chunk)
            return bytes(data)
    raise ValueError("redirect loop")


def api(url, params=None, budget=None):
    return json.loads(fetch(url, params, budget))


def osf_files(node, budget, depth=0, prefix=""):
    folders = [(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/", prefix, depth)]
    for _ in range(60):
        if not folders:
            return
        url, prefix, level = folders.pop(0)
        page = api(url, budget=budget)
        for entry in page["data"]:
            a = entry["attributes"]
            name = prefix + a["name"]
            if a["kind"] == "folder":
                if level < 3:
                    folders.append(
                        (
                            entry["relationships"]["files"]["links"]["related"]["href"],
                            name + "/",
                            level + 1,
                        )
                    )
            else:
                yield name, a.get("size"), entry["links"]["download"]
        if nxt := page["links"].get("next"):
            folders.insert(0, (nxt, prefix, level))


def osf_project(node, budget):
    base = "https://api.osf.io/v2/"
    try:
        project = api(f"{base}nodes/{node}/", budget=budget)["data"]
    except requests.HTTPError as e:
        if e.response.status_code != 404:
            raise
        registration = api(f"{base}registrations/{node}/", budget=budget)["data"]
        node = (
            (registration["relationships"].get("registered_from") or {}).get("data")
            or {}
        ).get("id")
        if not node:
            yield from osf_files(registration["id"], budget)
            return
        try:
            project = api(f"{base}nodes/{node}/", budget=budget)["data"]
        except requests.HTTPError as unavailable:
            if unavailable.response.status_code not in {401, 403, 404}:
                raise
            yield from osf_files(registration["id"], budget)
            return
    projects = [(project, 0, "")]
    for _ in range(16):
        if not projects:
            return
        project, depth, prefix = projects.pop(0)
        node = project["id"]
        yield from osf_files(node, budget, depth, prefix)
        if depth < 3:
            for child in api(f"{base}nodes/{node}/children/", budget=budget)["data"]:
                if child["attributes"].get("public"):
                    projects.append((child, depth + 1, prefix + child["id"] + "/"))


def files(repo, local, budget):
    if local:
        for p in sorted(local.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.resolve().is_relative_to(local.resolve())
            ):
                yield p.relative_to(local).as_posix(), p.stat().st_size, p
        return
    host, ref = repo.split(":", 1)
    if host == "osf":
        yield from islice(osf_project(ref, budget), MAX_FILES)
    elif host == "zenodo":
        record = api(f"https://zenodo.org/api/records/{ref}", budget=budget)
        for f in record.get("files", []):
            yield f["key"], f.get("size"), f["links"]["self"]
    elif host == "github":
        tree = api(
            f"https://api.github.com/repos/{ref}/git/trees/HEAD",
            {"recursive": 1},
            budget,
        )
        for f in tree["tree"]:
            if f["type"] == "blob" and f["mode"] != "120000":
                yield (
                    f["path"],
                    f.get("size"),
                    f"https://raw.githubusercontent.com/{ref}/{tree['sha']}/{quote(f['path'])}",
                )


def decode(raw):
    if b"\x00" in raw:
        raise ValueError("binary file")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_table(ext, raw, emit):
    if ext == ".xlsx":
        return workbook(raw, emit)
    if ext in (".csv", ".tsv"):
        text = decode(raw)
        sep = "\t" if ext == ".tsv" else max(",;\t", key=text.partition("\n")[0].count)
        return table(csv.reader(io.StringIO(text, newline=""), delimiter=sep), emit)
    if ext == ".dta":
        import pandas as pd

        frame = pd.read_stata(io.BytesIO(raw), convert_categoricals=False)
    else:
        import pyreadstat

        try:
            frame, _ = pyreadstat.read_sav(io.BytesIO(raw))
        except pyreadstat.ReadstatError as exc:
            raise ValueError("invalid SPSS file") from exc
    return table(
        chain([list(frame.columns)], frame.itertuples(index=False, name=None)), emit
    )


def eligible(name):
    return (
        Path(name).suffix.lower() in TABLES | SCRIPTS | {".zip"}
        and "__MACOSX" not in name
        and not Path(name).name.startswith("._")
    )


def package_files(repo, local, report):
    budget = Budget()
    expanded = Budget()
    count = 0
    for name, size, source in files(repo, local, budget):
        if count >= MAX_FILES or min(budget.remaining, expanded.remaining) <= 0:
            return
        if not eligible(name):
            continue
        if size and size > min(MAX_FILE, budget.remaining):
            report.counts["skipped_size"] += 1
            continue
        count += 1
        try:
            if isinstance(source, Path):
                raw = source.read_bytes()
                budget.remaining -= len(raw)
            else:
                raw = fetch(source, budget=budget)
            report.counts["files_fetched"] += 1
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    if len(z.infolist()) > 5000:
                        raise LimitExceeded()
                    for member in z.infolist():
                        if count >= MAX_FILES:
                            return
                        if (
                            not allowed(member)
                            or member.file_size > expanded.remaining
                            or not eligible(member.filename)
                            or member.filename.lower().endswith(".zip")
                        ):
                            continue
                        count += 1
                        expanded.remaining -= member.file_size
                        report.counts["archive_members"] += 1
                        yield name + "!" + member.filename, z.read(member)
            elif len(raw) <= expanded.remaining:
                expanded.remaining -= len(raw)
                yield name, raw
        except LimitExceeded:
            report.counts["skipped_size"] += 1
        except INPUT_ERRORS as e:
            report.error(name, e)


def scan(item, local=None):
    report = Report()
    scripts = []
    missing = {}
    repo = item["repo"]

    def emitter(name):
        return lambda *args, **kw: report.emit(*args, file=name, **kw)

    try:
        for name, raw in package_files(repo, local, report):
            ext = Path(name).suffix.lower()
            try:
                if ext in SCRIPTS:
                    scripts.append((name, ext, decode(raw)))
                else:
                    for var in read_table(ext, raw, emitter(name)):
                        missing[var] = name
                    report.counts["datasets_parsed"] += 1
            except LimitExceeded:
                report.counts["skipped_size"] += 1
            except ImportError:
                report.counts["missing_reader" + ext] += 1
            except INPUT_ERRORS as e:
                report.error(name, e)
    except LimitExceeded:
        report.counts["skipped_size"] += 1
    except INPUT_ERRORS as e:
        report.error(repo, e)
    for name, ext, source in scripts:
        try:
            if ext in {".do", ".ado"}:
                stata(source, missing, emitter(name))
            else:
                r_code(source, ext, emitter(name))
            report.counts["scripts_parsed"] += 1
        except INPUT_ERRORS as e:
            report.error(name, e)
    for hit in report.hits:
        hit["repo"] = repo
        hit["fingerprint"] = hashlib.sha256(
            json.dumps(hit, sort_keys=True).encode()
        ).hexdigest()
        hit.update(item)
    return report


ISSNS = "0002-8282|0033-5533|0022-3808|0012-9682|0034-6527|0003-0554|0092-5853|0022-3816|0956-7976|0022-3514|2397-3374|0749-5978|0022-1031|0025-1909|1047-7039"
OA = "https://api.openalex.org/works"
FIELDS = "doi,title,publication_year,cited_by_count,primary_location,primary_topic,type"
SOCIAL = re.compile(
    r"econom|politic|psycholog|behavio|manag|social science|business|marketing|financ|sociolog|personality|organizational|public opinion|judgment|cognit|public choice|labor studies",
    re.IGNORECASE,
)
LINKS = re.compile(
    r"(?<![\w.-])(?:www\.)?(?:osf\.io/([a-z0-9]{5})(?![a-z0-9])|(?:zenodo\.org/records?/|10\.5281/zenodo\.)(\d+)|github\.com/([\w.-]+/[\w.-]+))",
    re.IGNORECASE,
)


def oa(path="", **params):
    if token := audit_db.get_env("OPENALEX_API_KEY"):
        params["api_key"] = token
    return api(OA + path, params)


def doi(s):
    return re.sub(r"^https?://(?:dx\.)?doi.org/", "", (s or "").strip().lower())


def metadata(work):
    location = work.get("primary_location") or {}
    return {
        "doi": doi(work.get("doi")),
        "title": work.get("title") or "",
        "year": work.get("publication_year"),
        "journal": (location.get("source") or {}).get("display_name") or "",
        "citations": work.get("cited_by_count", 0),
    }


def crossref(article):
    a = api("https://api.crossref.org/works/" + quote(article))["message"]
    if a.get("type") == "journal-article":
        return {
            "doi": article,
            "title": a["title"][0],
            "journal": a["container-title"][0],
            "year": a["published"]["date-parts"][0][0],
            "citations": a.get("is-referenced-by-count", 0),
        }


def datacite(source, args, checked, report):
    prefix = "10.17605" if source == "osf" else "10.5281"
    query = (
        "relatedIdentifiers.relationType:(IsSupplementTo OR IsReferencedBy OR References) "
        'AND titles.title:(replication OR "data and code" OR "code and data") '
        'AND (psycholog* OR economic* OR "political science" OR "management science" OR behavior* OR survey OR Qualtrics OR econometrics OR "social science")'
    )
    links = {}
    for page in range(1, 6):
        result = api(
            "https://api.datacite.org/dois",
            {
                "prefix": prefix,
                "query": query,
                "sort": "-created",
                "page[size]": 200,
                "page[number]": page,
                "fields[dois]": "doi,relatedIdentifiers,titles",
            },
        )
        for d in result["data"]:
            a = d["attributes"]
            if not (m := LINKS.search(d["id"])):
                continue
            repo = source + ":" + (m[1] or m[2]).lower()
            if repo in checked:
                continue
            for rel in a.get("relatedIdentifiers") or []:
                article = doi(rel.get("relatedIdentifier"))
                typ = rel.get("relationType")
                if typ not in (
                    "IsSupplementTo",
                    "IsReferencedBy",
                    "References",
                ) or not re.fullmatch(r"10\.\d{4,9}/[\w./()_-]+", article):
                    continue
                if article in checked or re.match(
                    r"10\.(?:17605|5281|7910|6084|48550|21203|1101|2139|23668|48349|13140|17632|312\d\d)/",
                    article,
                ):
                    continue
                links.setdefault(article, (repo, a["titles"][0]["title"], typ))
        if len(links) >= args.limit * 2 or not result.get("links", {}).get("next"):
            break
    keys = list(links)
    for pos in range(0, len(keys), 40):
        batch = keys[pos : pos + 40]
        works = oa(filter="doi:" + "|".join(batch), select=FIELDS, per_page=40)[
            "results"
        ]
        by_doi = {doi(w["doi"]): w for w in works}
        for article in batch:
            repo, title, typ = links[article]
            work = by_doi.get(article)
            if work and work.get("type") != "article":
                continue
            info = metadata(work) if work else None
            if not info or not all(info.get(k) for k in ("title", "journal", "year")):
                try:
                    info = crossref(article)
                except INPUT_ERRORS as e:
                    report.error(article, e)
                    continue
            topic = (work or {}).get("primary_topic") or {}
            if not info or not SOCIAL.search(
                info["journal"] + " " + str(topic.get("field") or "")
            ):
                continue
            if typ == "References":
                words = set(re.findall(r"\w{4,}", info["title"].lower()))
                if len(words) < 4 or len(
                    words & set(re.findall(r"\w{4,}", title.lower()))
                ) < 0.75 * len(words):
                    continue
            yield dict(source=source, repo=repo, **info)


def repositories(text):
    for m in LINKS.finditer(unquote(text)):
        if m[1] and m[1].lower() not in {"users", "files", "views", "nodes", "login"}:
            yield "osf:" + m[1].lower()
        elif m[2]:
            yield "zenodo:" + m[2]
        elif m[3]:
            slug = m[3].rstrip(".").removesuffix(".git")
            if all(x and x not in (".", "..") for x in slug.split("/")):
                yield "github:" + slug.lower()


def article_text(content):
    if content.startswith(b"%PDF"):
        import pymupdf

        with pymupdf.open(stream=content, filetype="pdf") as doc:
            return "\n".join(p.get_text() for p in islice(doc, 40))
    return content.decode(errors="ignore")


def paper_links(work, report):
    urls = []
    for location in [
        work.get("primary_location"),
        work.get("best_oa_location"),
        *(work.get("locations") or []),
    ]:
        if location:
            urls.extend(
                location.get(k)
                for k in ("pdf_url", "landing_page_url")
                if location.get(k)
            )
    words = work.get("abstract_inverted_index") or {}
    abstract = " ".join(
        w for _, w in sorted((p, w) for w, ps in words.items() for p in ps)
    )
    links = list(repositories(abstract + " " + " ".join(urls)))
    if links:
        return links
    budget = Budget()
    for url in list(dict.fromkeys(urls))[:3]:
        if not url.startswith("https://"):
            continue
        try:
            text = article_text(fetch(url, budget=budget))
            links = []
            for m in LINKS.finditer(text):
                if re.search(
                    r"(?:data|code|materials|replication|available|repository|scripts|analys)",
                    text[max(0, m.start() - 250) : m.end() + 80],
                    re.IGNORECASE,
                ):
                    links.extend(repositories(m[0]))
            if links:
                return links
        except LimitExceeded:
            report.counts["skipped_size"] += 1
        except INPUT_ERRORS as e:
            report.error(doi(work["doi"]) + " " + str(urlsplit(url).hostname), e)
    return []


def openalex(args, checked, report):
    filters = f"primary_location.source.issn:{ISSNS},type:article,cited_by_count:>{args.min_citations - 1},publication_year:>{args.since_year - 1}"
    query = '"osf.io" OR "github.com" OR "zenodo"'
    seen = set()
    for search in [
        {"filter": filters + ",abstract.search:" + query},
        {"filter": filters, "search": query},
    ]:
        result = oa(
            **search,
            select=FIELDS + ",abstract_inverted_index,best_oa_location,locations",
            per_page=min(100, max(30, args.limit * 3)),
            sort="cited_by_count:desc",
        )
        pending = []
        for w in result["results"]:
            info = metadata(w)
            if not info["doi"] or info["doi"] in checked | seen:
                continue
            seen.add(info["doi"])
            if not any(LINKS.search(s) for s in w.get("abstract_inverted_index") or {}):
                pending.append(w)
                continue
            for repo in paper_links(w, report):
                if repo not in checked:
                    yield dict(source="openalex", repo=repo, **info)
        for w in pending[: max(5, args.limit)]:
            for repo in paper_links(w, report):
                if repo not in checked:
                    yield dict(source="openalex", repo=repo, **metadata(w))


def discover(source, args, checked):
    report = Report()
    items = []
    try:
        stream = (
            openalex(args, checked, report)
            if source == "openalex"
            else datacite(source, args, checked, report)
        )
        for item in stream:
            if any(item["repo"] == i["repo"] or item["doi"] == i["doi"] for i in items):
                continue
            items.append(item)
            if len(items) >= (
                math.ceil(args.limit / len(args.sources))
                if source == "openalex"
                else args.limit
            ):
                break
    except INPUT_ERRORS as e:
        report.error(source, e)
    return items, report


def resolve(conn, items):
    articles = list({i["doi"] for i in items})
    existing = {}
    private = set()
    for row in conn.execute(
        """
        SELECT pmcid,lower(doi) AS article,is_private AS protected FROM grade_s_candidates WHERE lower(doi)=ANY(%s)
        UNION ALL
        SELECT pmcid,lower(doi),is_embargoed FROM papers WHERE lower(doi)=ANY(%s)
        ORDER BY pmcid
    """,
        (articles, articles),
    ):
        existing.setdefault(row["article"], row["pmcid"])
        if row["protected"]:
            private.add(row["article"])
    for item in items:
        article = item["doi"]
        item["paper_id"] = existing.get(article, "DOI_" + article.replace("/", "_"))
    return private


def enqueue(hits):
    inserted = {}
    with audit_db.connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(99001)")
        private = resolve(conn, hits)
        next_id = conn.execute(
            "SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits"
        ).fetchone()["id"]
        for hit in hits:
            pid = hit["paper_id"]
            if hit["doi"] in private:
                continue
            if conn.execute(
                "SELECT 1 FROM scanner_hits WHERE paper_id=%s AND scanner_name=%s AND evidence_json->>'fingerprint'=%s",
                (pid, SCANNER, hit["fingerprint"]),
            ).fetchone():
                continue
            present = conn.execute(
                """SELECT doi,is_private AS protected FROM grade_s_candidates WHERE pmcid=%s
                                   UNION ALL SELECT doi,is_embargoed FROM papers WHERE pmcid=%s""",
                (pid, pid),
            ).fetchall()
            if any(
                row["protected"] or doi(row["doi"]) != hit["doi"] for row in present
            ):
                continue
            if not present:
                conn.execute(
                    """INSERT INTO grade_s_candidates(pmcid,doi,title,journal,year,citations,corpus_source)
                                VALUES (%s,%s,%s,%s,%s,%s,'social_science_replication')""",
                    (
                        pid,
                        hit["doi"],
                        hit["title"],
                        hit["journal"],
                        hit["year"],
                        hit["citations"],
                    ),
                )
            conn.execute(
                """INSERT INTO scanner_hits(id,paper_id,scanner_name,score,status,summary,evidence_json)
                            VALUES (%s,%s,%s,0.9,'new',%s,%s)""",
                (
                    next_id,
                    pid,
                    SCANNER,
                    hit["kind"].replace("_", " ") + " in " + hit["file"],
                    Jsonb(hit),
                ),
            )
            inserted[next_id] = (pid, hit["fingerprint"])
            next_id += 1
        actual = {
            r["id"]: (r["paper_id"], r["fp"])
            for r in conn.execute(
                """SELECT id,paper_id,evidence_json->>'fingerprint' AS fp FROM scanner_hits
              WHERE id=ANY(%s) AND scanner_name=%s""",
                (list(inserted), SCANNER),
            )
        }
        if inserted != actual:
            raise RuntimeError("hit readback mismatch")
    if inserted:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_db_invariants.py"), "--strict"],
            stdout=sys.stderr,
            check=False,
        )
    return len(inserted)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", default="osf,zenodo,openalex")
    p.add_argument("--limit", type=int, default=25)
    p.add_argument("--min-citations", type=int, default=15)
    p.add_argument("--since-year", type=int, default=2016)
    for arg in ("checked-file", "out", "local-dir"):
        p.add_argument("--" + arg, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--enqueue", action="store_true")
    mode.add_argument("--dry-run", dest="enqueue", action="store_false")
    p.set_defaults(enqueue=False)
    args = p.parse_args()
    args.sources = list(
        dict.fromkeys(
            s.strip().removeprefix("datacite_") for s in args.sources.split(",")
        )
    )
    if set(args.sources) - {"osf", "zenodo", "openalex"} or args.limit <= 0:
        p.error("expected osf, zenodo, openalex and a positive limit")
    if args.local_dir and (args.enqueue or not args.local_dir.is_dir()):
        p.error("local scans require an existing directory and dry-run mode")
    checked = (
        set(args.checked_file.read_text().splitlines())
        if args.checked_file and args.checked_file.exists()
        else set()
    )
    result = Report()
    packages = []
    completed = set()
    details = []

    def merge(r):
        result.counts.update(r.counts)
        result.hits.extend(r.hits)
        result.errors.extend(r.errors)

    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.local_dir:
            repo = "local:" + str(args.local_dir.resolve())
            if repo not in checked:
                packages.append({"source": "local", "repo": repo})
        else:
            sources = []
            for items, report in pool.map(
                lambda s: discover(s, args, checked), args.sources
            ):
                merge(report)
                sources.append(items)
            seen = set()
            for item in chain.from_iterable(zip_longest(*sources)):
                if item and item["repo"] not in seen and item["doi"] not in seen:
                    packages.append(item)
                    seen.update([item["repo"], item["doi"]])
                    if len(packages) == args.limit:
                        break
            if packages and audit_db.get_env("DATABASE_URL"):
                with audit_db.connect() as conn:
                    conn.execute("SET TRANSACTION READ ONLY")
                    resolve(conn, packages)
            else:
                for item in packages:
                    item["paper_id"] = "DOI_" + item["doi"].replace("/", "_")
        result.counts["packages_discovered"] = len(packages)
        print(f"Discovered {len(packages)} packages", file=sys.stderr, flush=True)
        for item, report in zip(
            packages, pool.map(lambda i: scan(i, args.local_dir), packages)
        ):
            merge(report)
            print(item["repo"], dict(report.counts), file=sys.stderr, flush=True)
            details.append(dict(**item, counts=report.counts))
            if not report.errors:
                completed.add(item["repo"])
                if "doi" in item:
                    completed.add(item["doi"])
    if args.enqueue and result.hits:
        result.counts["enqueued"] = enqueue(result.hits)
    output = json.dumps(
        {
            "scanner": SCANNER,
            "counts": result.counts,
            "errors": result.errors,
            "packages": details,
            "hits": result.hits,
        },
        indent=2,
        allow_nan=False,
    )
    if args.out:
        args.out.write_text(output + "\n")
        print(json.dumps(result.counts))
    else:
        print(output)
    if args.checked_file:
        with args.checked_file.open("a") as f:
            for key in sorted(completed - checked):
                print(key, file=f)


if __name__ == "__main__":
    main()
