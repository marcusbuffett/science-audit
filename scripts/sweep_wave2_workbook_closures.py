import argparse
import csv
import hashlib
import io
import json
import math
import re
import resource
import signal
import struct
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import islice, pairwise
from pathlib import Path

from lxml import etree
from openpyxl.formula.translate import Translator
from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter

ROOT = Path(__file__).resolve().parents[1] / "data_tmp"
BENCH = ROOT / "shadow_bench_500"
ORIGINS = Path("/tmp/wave2a_origins")
RULES = ["292", "291", "1377", "1376", "2451"]
MEAN = re.compile(r"(?:mean|average|avg)\.?", re.IGNORECASE)
SD = re.compile(
    r"(?:s\.?\s*(?:d|e\.?\s*m?)\.?|std\.?\s*dev\.?|standard (?:deviation|error(?: of (?:the )?mean)?))",
    re.IGNORECASE,
)
UNITS = r"days?|d|months?|mos?|m|hours?|hrs?|h|weeks?|wks?|w|years?|yrs?|y"
TIME = re.compile(rf"(?:({UNITS})[\s_-]*(\d+)|(\d+)[\s_-]*({UNITS}))", re.IGNORECASE)
AXIS = re.compile(rf"(?:time\s*)?[\[(]?({UNITS})[\])]?", re.IGNORECASE)
TRANSFORM = re.compile(
    r"normaliz|normalis|fold[ -]?change|\blog(?:2|10)?\b|relative to|z.score|% (?:of|change)|change from|Δ",
    re.IGNORECASE,
)
DERIVED = re.compile(
    r"calibrat|imput|forecast|simulat|interpolat|modelled|modeled|predicted|derived|conversion|converted|rescal|allocated|composite score|change (?:from|score)|delta\b|Δ",
    re.IGNORECASE,
)
TEMPLATE = re.compile(
    r"error[ -]?bar|fixed (?:cv|error)|relative (?:error|sd)|coefficient of variation|%|template",
    re.IGNORECASE,
)
BLOOD = re.compile(
    r"^(wbc|white blood cells?|leu[ck]ocytes?|neut(?:ro(?:phils?)?)?|lymph(?:ocytes?)?|mono(?:cytes?)?|eos(?:inophils?)?|baso(?:phils?)?|cd[348]\+?|total t)(?=$|[\s(\[/,#])",
    re.IGNORECASE,
)
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
DIRECT = re.compile(rf"([A-Z]{{1,3}}\d+)([+*/-])({NUMBER})")
REVERSE = re.compile(rf"({NUMBER})([*+])([A-Z]{{1,3}}\d+)")
CELL = re.compile(rb"<(?:\w+:)?c\b([^>]*?)(?<!/)>(.*?)</(?:\w+:)?c>", re.DOTALL)
REF = re.compile(rb'\br="([A-Z]+\d+)"')
VALUE = re.compile(rb"<(?:\w+:)?v>([^<]*)<")
FORMULA = re.compile(rb"<(?:\w+:)?f\b([^>]*)(?:/\s*>|>(.*?)</(?:\w+:)?f>)", re.DOTALL)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def scalar(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except ValueError:
        return x.strip()


def address(r, c, flip=False):
    if flip:
        r, c = c, r
    return f"{get_column_letter(c)}{r}"


def operation(f):
    f = f.upper().replace("$", "").replace(" ", "").lstrip("=+")
    if m := DIRECT.fullmatch(f):
        return m[1], m[2], float(m[3])
    if m := REVERSE.fullmatch(f):
        return m[3], m[2], float(m[1])
    return None, None, None


def xml(data):
    return etree.fromstring(
        data, etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
    )


def xlsx(path, budget, stats):
    with zipfile.ZipFile(path) as z:

        def read(name, limit):
            with z.open(name) as f:
                buf = f.read(limit)
                if len(buf) < z.getinfo(name).file_size:
                    stats[
                        "capped_" + ("strings" if "sharedStrings" in name else "sheets")
                    ] += 1
                return buf

        links = {
            e.get("Id"): e.get("Target")
            for e in xml(z.read("xl/_rels/workbook.xml.rels"))
        }
        sheets = []
        for s in xml(z.read("xl/workbook.xml")).findall(".//{*}sheet"):
            target = links[next(v for k, v in s.items() if k.endswith("}id"))]
            name = target.lstrip("/") if target.startswith("/") else "xl/" + target
            if "worksheets/" in name:
                sheets.append((s.get("name"), name))
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss = xml(read("xl/sharedStrings.xml", min(4000000, budget)))
            strings = [
                "".join(t.text or "" for t in e.iterfind(".//{*}t")).strip() for e in ss
            ]
        sizes = sorted(z.getinfo(name).file_size for _, name in sheets)
        cap = 0
        for i, size in enumerate(sizes):
            cap = max(32768, min(3000000, budget // (len(sizes) - i)))
            if size > cap:
                break
            budget -= size
        for title, name in sheets:
            data = read(name, cap)
            cells, formulas, shared = {}, {}, {}
            for m in CELL.finditer(data):
                attrs, body = m.groups()
                ref = REF.search(attrs)
                if not ref:
                    continue
                loc = ref[1].decode()
                value = VALUE.search(body)
                v = None
                if b't="inlineStr"' in attrs:
                    v = "".join(xml(b"<cell>" + body + b"</cell>").itertext()).strip()
                elif value and value[1]:
                    if b't="s"' in attrs:
                        idx = int(value[1])
                        if idx < len(strings):
                            v = strings[idx]
                    elif b't="e"' not in attrs and b't="b"' not in attrs:
                        v = scalar(value[1].decode("utf8", "replace"))
                if v is None and b"<f" not in body:
                    continue
                pos = coordinate_to_tuple(loc)
                if v is not None and v != "":
                    cells[pos] = v
                if b"<f" in body and (fm := FORMULA.search(body)):
                    f = (fm[2] or b"").decode("utf8", "replace")
                    if si := re.search(rb'\bsi="(\d+)"', fm[1]):
                        if f:
                            shared[si[1]] = (loc, f)
                        elif si[1] in shared:
                            origin, base = shared[si[1]]
                            if operation(base)[0]:
                                f = Translator(
                                    "=" + base, origin=origin
                                ).translate_formula(loc)[1:]
                    formulas[pos] = f
            yield title, cells, formulas


def xls(path, budget, stats):
    import xlrd
    from xlrd.formula import FMLA_TYPE_CELL, decompile_formula
    from xlrd.sheet import unpack_RK

    with xlrd.open_workbook(path, on_demand=True, logfile=io.StringIO()) as book:
        if book.biff_version != 80:
            raise ValueError("expected BIFF8")
        for title, start in zip(book.sheet_names(), book._sh_abs_posn):
            book._position = start
            cells, formulas = {}, {}
            while book._position < start + min(1200000, budget // book.nsheets):
                code, _, data = book.get_record_parts()
                if code == 10:
                    break
                if code not in (0x203, 0xFD, 0x27E, 0xBD, 6):
                    continue
                r, c = struct.unpack_from("<HH", data)
                key = r + 1, c + 1
                if code == 0xFD:
                    cells[key] = book._sharedstrings[
                        struct.unpack_from("<I", data, 6)[0]
                    ].strip()
                elif code == 0x27E:
                    cells[key] = unpack_RK(data[6:10])
                elif code == 0xBD:
                    for j in range(4, len(data) - 2, 6):
                        cells[r + 1, c + 1 + (j - 4) // 6] = unpack_RK(
                            data[j + 2 : j + 6]
                        )
                else:
                    if code == 6:
                        tokens = data[22 : 22 + struct.unpack_from("<H", data, 20)[0]]
                        formulas[key] = ""
                        if len(tokens) in (9, 15) and tokens[-1] in (3, 4, 5, 6):
                            formulas[key] = (
                                decompile_formula(
                                    book,
                                    tokens,
                                    len(tokens),
                                    FMLA_TYPE_CELL,
                                    browx=r,
                                    bcolx=c,
                                )
                                or ""
                            )
                        if data[12:14] == b"\xff\xff":
                            continue
                    cells[key] = struct.unpack_from("<d", data, 6)[0]
            else:
                stats["capped_sheets"] += 1
            yield title, cells, formulas


def sheets(path, budget, stats):
    if path.suffix.lower() == ".csv":
        cells, forms = {}, {}
        with path.open(encoding="utf-8-sig", errors="replace") as f:
            for r, row in enumerate(csv.reader(islice(f, 2001)), 1):
                if r > 2000 or len(cells) > 50000:
                    stats["capped_sheets"] += 1
                    break
                for c, x in enumerate(row, 1):
                    if x.startswith("="):
                        forms[r, c] = x[1:]
                    elif x.strip():
                        cells[r, c] = scalar(x)
        yield path.stem, cells, forms
    elif path.suffix.lower() == ".xls":
        yield from xls(path, budget, stats)
    else:
        yield from xlsx(path, budget, stats)


def context(g, r, c, end):
    return " ".join(
        x[:160]
        for i in range(max(1, r - 2), r + 1)
        for j in range(max(1, c - 2), end + 1)
        if isinstance(x := g.get((i, j)), str)
    )


def time_label(x):
    if not isinstance(x, str):
        return
    if x.lower() in ("baseline", "pre-treatment", "pretreatment"):
        return "", 0
    if m := TIME.fullmatch(x):
        return (m[1] or m[4])[0].lower(), int(m[2] or m[3])


PANEL = re.compile(
    r"((?:supp(?:lementary)?\s*)?(?:fig(?:ure)?|table)\.?\s*\d+[a-z]?)\s*[-_:]\s*(.+)",
    re.IGNORECASE,
)
NON_SUBJECT = re.compile(
    r"wavelength|wavenumber|frequency \(hz\)|spectr(?:um|al)|mass.to.charge|retention time|vehicle|fold.change|normalized",
    re.IGNORECASE,
)


def compare(known, where, baseline, follow):
    if len(set(baseline) - {0}) < 4:
        return
    for t, (values, loc) in follow.items():
        matches = known[baseline, t]
        for previous, other, place in matches:
            if previous == where:
                continue
            a, b = (
                PANEL.fullmatch(previous[1].lower()),
                PANEL.fullmatch(where[1].lower()),
            )
            if a and b and a[1] == b[1] and a[2] != b[2]:
                continue
            diffs = [
                i
                for i, (a, b) in enumerate(zip(values, other), 1)
                if abs(a - b) > 0.01 and abs(a - b) > 0.15 * max(abs(a), abs(b))
            ]
            if len(diffs) >= 2:
                yield {
                    "rule": "292",
                    "at": loc,
                    "other": previous,
                    "other_at": place,
                    "time": t,
                    "baseline": baseline,
                    "values": values,
                    "other_values": other,
                    "subjects": diffs,
                }
        matches.append((where, values, loc))


def shifted(g, forms, addr, axis, labels, c, header):
    if len(labels) < 5:
        return
    right = c + 1
    while right < c + 513 and any(
        (r, right) in g or (r, right) in forms for r in labels[:20]
    ):
        right += 1
    hdr = [j for j in range(c + 1, right) if g.get((header, j)) is not None]
    groups = [c + 1]
    if len(hdr) > 1 and len(hdr) <= (right - c - 1) // 2:
        groups += [j for j in hdr if j > c + 1]
    groups.append(right)
    for left, end in pairwise(groups):
        title = context(g, header, left, end - 1)
        if end - left < 6 or DERIVED.search(title) or TRANSFORM.search(title):
            continue
        cols = [
            j
            for j in range(left, end)
            if not re.search(
                r"\b(?:sd|sem|mean|avg|average|total|median)\b",
                str(g.get((header, j))),
                re.IGNORECASE,
            )
        ]
        if len(cols) < 6:
            continue
        for r in labels:
            offsets = defaultdict(list)
            for j in cols:
                f = forms.get((r, j))
                if not f:
                    continue
                ref, op, k = operation(f)
                if op not in ("+", "-") or not k:
                    continue
                delta = k if op == "+" else -k
                for src in (r - 1, r + 1):
                    if src not in axis or ref != addr(src, j):
                        continue
                    x, y = g.get((src, j)), g.get((r, j))
                    if number(x) and (
                        y is None or (number(y) and abs(y - x - delta) <= 1e-9)
                    ):
                        offsets[src, delta].append((j, x))
            for (src, delta), pairs in offsets.items():
                if (
                    len(pairs) >= max(6, 0.9 * len(cols))
                    and len({x for _, x in pairs}) >= 5
                ):
                    yield {
                        "rule": "2451",
                        "time": axis[r],
                        "source_time": axis[src],
                        "offset": delta,
                        "group": g.get((header, left)),
                        "subjects": len(cols),
                        "count": len(pairs),
                        "source": [addr(src, j) for j, _ in pairs],
                        "at": [addr(r, j) for j, _ in pairs],
                    }


def times(g, forms, addr, where, known, tags):
    for r, c, x in tags:
        unit = AXIS.fullmatch(x)
        label = time_label(x)
        if not unit and (
            not label or (label[1] and (not forms or time_label(g.get((r - 1, c)))))
        ):
            continue
        start = r + 1 if unit else r
        axis = {}
        for i in range(start, start + 512):
            v = g.get((i, c))
            t = (unit[1][0].lower(), v) if unit and number(v) else time_label(v)
            if not t or (
                axis and (t[1] <= axis[i - 1][1] or axis[i - 1][0] not in ("", t[0]))
            ):
                break
            axis[i] = t
        if len(axis) < 2:
            continue
        if forms and not DERIVED.search(where[1]) and not TRANSFORM.search(where[1]):
            yield from shifted(g, forms, addr, axis, list(axis), c, start - 1)
        if axis[start][1] != 0:
            continue
        for step in (1, -1):
            cols = []
            j = c + step
            while number(g.get((start, j))) and len(cols) < 513:
                cols.append(j)
                j += step
            if not 4 <= len(cols) <= 512:
                continue
            cols.sort()
            title = context(g, start, min(c, cols[0]), max(c, cols[-1]))
            if TRANSFORM.search(title + " " + where[1]) or NON_SUBJECT.search(title):
                continue
            base = tuple(g[start, j] for j in cols)
            follow = {}
            for i, t in axis.items():
                if i == start:
                    continue
                values = tuple(g.get((i, j)) for j in cols)
                if all(map(number, values)):
                    follow[t] = (values, addr(i, cols[0]))
            yield from compare(known, where, base, follow)


def blood_label(x):
    m = BLOOD.match(x)
    if not m or re.search(
        r"%|percent|fraction|ratio|frequency|proportion|\bgating\b", x, re.IGNORECASE
    ):
        return
    kind = m[1].lower().rstrip("+")[:3]
    if kind in ("whi", "leu"):
        kind = "wbc"
    if kind == "tot":
        kind = "cd3"
    tail = x[m.end() :].lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    tail = re.sub(r"t[- ]?cells?|cells?|counts?|absolute|numbers?|[#(),\[\]]", "", tail)
    if tail in ("/ul", "/mm3", "/mm³"):
        unit = "ul"
    elif tail in ("10^9/l", "109/l", "10⁹/l", "x10^9/l", "10^3/ul"):
        unit = "k"
    elif not tail:
        unit = ""
    else:
        return
    return kind, unit


def blood(g, addr, tags):
    blocks = defaultdict(dict)
    for r, c, x in tags:
        name, unit = blood_label(x)
        if not unit:
            above = g.get((r - 1, c))
            below = g.get((r + 1, c))
            for label in (above, below):
                if isinstance(label, str) and re.search(
                    r"[%/]|percent|fraction|10\^", label, re.IGNORECASE
                ):
                    parsed = blood_label("WBC " + label)
                    if not parsed:
                        unit = None
                    else:
                        unit = parsed[1]
                    break
            if unit is None:
                continue
        if number(g.get((r, c + 1))):
            width = 0
            while width < 512 and number(g.get((r, c + width + 1))):
                width += 1
            rows = []
            for i in range(r, r + 512):
                if i > r and g.get((i, c)) is not None:
                    break
                row = [(i, j) for j in range(c + 1, c + 1 + width)]
                if not all(number(g.get(k)) for k in row):
                    break
                rows.append(row)
            key = ("block", len(rows), width, unit)
        else:
            rows = []
            offset = 2 if isinstance(g.get((r + 1, c)), str) and unit else 1
            for i in range(r + offset, r + 513):
                if not number(g.get((i, c))):
                    break
                rows.append([(i, c)])
            key = ("column", r + offset, len(rows), unit)
        if not rows:
            continue
        flat = [p for row in rows for p in row]
        vals = [g[p] for p in flat]
        if min(vals) < 0 or (
            not unit and (max(vals) <= 100 or any(v != int(v) for v in vals))
        ):
            continue
        blocks[key].setdefault(name, []).append(flat)
    for key, sets in blocks.items():
        for parent, children in [
            ("wbc", ["neu", "lym", "mon", "eos", "bas"]),
            ("cd3", ["cd4", "cd8"]),
        ]:
            if len(sets.get(parent, [])) != 1:
                continue
            if (
                parent == "wbc"
                and "lym" not in sets
                and "cd3" not in sets
                and "neu" in sets
                and "mon" in sets
            ):
                children += ["cd4", "cd8"]
            members = {k: sets[k][0] for k in children if len(sets.get(k, [])) == 1}
            if not members:
                continue
            for idx, pos in enumerate(sets[parent][0]):
                total = g[pos]
                if not key[-1] and total < 100:
                    continue
                values = {k: g[v[idx]] for k, v in members.items()}
                if sum(values.values()) > 1.05 * total:
                    yield {
                        "rule": "291",
                        "at": addr(*pos),
                        "parent": parent,
                        "total": total,
                        "parts": values,
                        "source": {k: addr(*v[idx]) for k, v in members.items()},
                        "unit": key[-1] or "inferred integer counts",
                        "exceeds": [k for k, v in values.items() if v > 1.05 * total],
                    }


def dispersion(g, forms, addr, tags, title):
    headers = defaultdict(list)
    for r, c, _ in tags:
        if SD.fullmatch(str(g.get((r, c + 1), ""))):
            headers[r].append(c)
    for r, cols in headers.items():
        cols.sort()
        ctx = title + " " + context(g, r, cols[0], cols[-1] + 1)
        if DERIVED.search(ctx):
            continue
        fixed = defaultdict(list)
        literals = defaultdict(list)
        clusters = defaultdict(list)
        for i in range(r + 1, r + 4097):
            row = []
            row_literals = []
            for c in cols:
                mean, sd = g.get((i, c)), g.get((i, c + 1))
                f = forms.get((i, c + 1))
                if not number(mean) or mean <= 0:
                    continue
                if f:
                    ref, op, k = operation(f)
                    if ref == addr(i, c) and (
                        (op == "/" and k > 1) or (op == "*" and 0 < k < 1)
                    ):
                        ratio = 1 / k if op == "/" else k
                        if sd is None or (
                            number(sd) and math.isclose(sd, mean * ratio, rel_tol=1e-9)
                        ):
                            fixed[ratio].append((addr(i, c + 1), "=" + f))
                if not number(sd) or sd <= 0:
                    continue
                row.extend((mean, sd))
                if f is None and (i, c) not in forms:
                    item = sd / mean, mean, addr(i, c + 1)
                    literals["column", c].append(item)
                    row_literals.append(item)
            if len(row_literals) >= 4:
                literals["row", i] = row_literals
            if not row and not any((i, j) in g for j in cols):
                break
            if len(row) != 2 * len(cols) or len(cols) < 3:
                continue
            name = g.get((i, cols[0] - 1))
            if not isinstance(name, str) or not name.strip() or DERIVED.search(name):
                continue
            label = re.sub(r"\s*[\[(].*?[\])]|[^a-z0-9]", "", name.lower())
            if not label:
                continue
            if re.search(
                r"\b(?:mg|ug|μg|kg|ml|mmol|mol|nmol|ng|pg|cm|mm|km|lbs?|oz)\b",
                name,
                re.IGNORECASE,
            ):
                continue
            shape = tuple(format(v / row[0], ".9g") for v in row)
            clusters[shape].append((label, name, addr(i, cols[0]), row))
        if not TEMPLATE.search(ctx):
            for factor, cells in fixed.items():
                if len(cells) >= 2:
                    yield {
                        "rule": "1377",
                        "mode": "formula",
                        "ratio": factor,
                        "cells": cells,
                    }
            for items in literals.values():
                if (
                    len({m for _, m, _ in items}) >= 4
                    and max(items)[0] - min(items)[0] < 1e-6
                ):
                    yield {
                        "rule": "1377",
                        "mode": "literal",
                        "ratio": min(items)[0],
                        "cells": items,
                    }
        for rows in clusters.values():
            unique = {label: (name, loc, v) for label, name, loc, v in rows}
            if len(unique) < 3:
                continue
            reference = rows[0][-1]
            good = []
            for name, loc, v in unique.values():
                factor = v[0] / reference[0]
                residual = max(abs(b - factor * a) / b for a, b in zip(reference, v))
                if residual <= 1e-10:
                    good.append((name, loc, factor, residual, v))
            precise = sum(
                len(format(x, ".12g").split("e")[0].replace(".", "").lstrip("0")) >= 6
                for a in good
                for x in a[4]
            )
            if len(good) >= 3 and len({a[2] for a in good}) >= 2 and precise >= 4:
                yield {"rule": "1376", "rows": good}


@lru_cache(16384)
def tag(x):
    if MEAN.fullmatch(x):
        return "mean"
    if AXIS.fullmatch(x) or time_label(x):
        return "time"
    if blood_label(x):
        return "blood"


def scan_sheet(where, cells, forms, known, stats):
    tags = defaultdict(list)
    for (r, c), x in cells.items():
        if isinstance(x, str) and len(x) < 120 and (k := tag(x)):
            tags[k].append((r, c, x))
    for k in tags:
        stats[k + "_sheets"] += 1
    if not tags:
        return
    violations = {}
    for flip in (False, True):

        def addr(r, c, flip=flip):
            return address(r, c, flip)

        if flip:
            cells = {(c, r): x for (r, c), x in cells.items()}
            forms = {(c, r): x for (r, c), x in forms.items()}
            tags = {k: [(c, r, x) for r, c, x in v] for k, v in tags.items()}
        if "time" in tags:
            yield from times(cells, forms, addr, where, known, tags["time"])
        if "mean" in tags:
            stats["mean_sd_pairs"] += sum(
                bool(SD.fullmatch(str(cells.get((r, c + 1), ""))))
                for r, c, _ in tags["mean"]
            )
            yield from dispersion(cells, forms, addr, tags["mean"], where[1])
        if "blood" in tags:
            for h in blood(cells, addr, tags["blood"]):
                if h["at"] not in violations or len(h["parts"]) > len(
                    violations[h["at"]]["parts"]
                ):
                    violations[h["at"]] = h
    yield from violations.values()


def timeout(*args):
    raise TimeoutError("paper exceeded 4s")


def scan(item):
    paper, files = item
    known = defaultdict(list)
    stats = Counter()
    hits, errors = [], []
    signal.signal(signal.SIGALRM, timeout)
    start = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, 4)
    try:
        for path in files:
            try:
                for title, cells, forms in sheets(path, 20000000 // len(files), stats):
                    stats["sheets"] += 1
                    stats["cells"] += len(cells)
                    stats["formulas"] += len(forms)
                    where = path.name, title
                    for h in scan_sheet(where, cells, forms, known, stats):
                        hits.append(dict(paper=paper, where=where, **h))
                stats[path.suffix.lower()] += 1
            except TimeoutError:
                raise
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                ArithmeticError,
                zipfile.BadZipFile,
                MemoryError,
                etree.XMLSyntaxError,
            ) as exc:
                errors.append([str(path), repr(exc)])
    except TimeoutError:
        stats["timeout"] += 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return {
        "paper": paper,
        "seconds": time.perf_counter() - start,
        "stats": stats,
        "hits": hits,
        "errors": errors,
    }


def books(root):
    return {
        d.name: sorted(
            p for p in d.iterdir() if p.suffix.lower() in (".xls", ".xlsx", ".csv")
        )
        for d in root.iterdir()
        if d.is_dir()
    }


def cached(exclude):
    out = defaultdict(dict)
    for p in sorted(ROOT.rglob("*.xlsx")):
        if BENCH in p.parents:
            continue
        m = re.search(r"(?:PMID|PMC)\d+", str(p.relative_to(ROOT)))
        if m and m[0] not in exclude and zipfile.is_zipfile(p):
            out[m[0]].setdefault(p.name, p)
    return {k: list(v.values()) for k, v in out.items()}


def limits():
    current = (
        int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
    )
    limit = current + 512 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def run(files, jobs):
    start = time.perf_counter()
    with ProcessPoolExecutor(jobs, initializer=limits) as pool:
        results = list(pool.map(scan, sorted(files.items())))
    hits = [h for r in results for h in r.pop("hits")]
    counts = Counter()
    for r in results:
        counts.update(r["stats"])
    summary = {
        "seconds": time.perf_counter() - start,
        "papers": len(files),
        "workbooks": sum(map(len, files.values())),
        "stats": counts,
        "timeouts": counts["timeout"],
        "incomplete_papers": sum(
            bool(r["stats"]["capped_sheets"] or r["stats"]["capped_strings"])
            for r in results
        ),
        "slowest": max(r["seconds"] for r in results),
        "errors": sum(len(r["errors"]) for r in results),
        "rules": {},
    }
    for rule in RULES + ["1376+1377"]:
        selected = [h for h in hits if h["rule"] in rule.split("+")]
        n = len({h["paper"] for h in selected})
        summary["rules"][rule] = {
            "hits": len(selected),
            "papers": n,
            "percent": 100 * n / len(files),
        }
    print(json.dumps(summary), flush=True)
    return {"summary": summary, "hits": hits, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--columns", action="store_true")
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    origins = books(ORIGINS)
    bench = {k: v for k, v in books(BENCH / "papers").items() if v}
    assert {k: len(v) for k, v in bench.items()} == {
        r["paper_id"]: r["n_workbooks"]
        for r in json.loads((BENCH / "manifest.json").read_text())
        if r["n_workbooks"]
    }
    report = {
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for files in origins.values()
            for p in files
        },
        "origins": run(origins, args.jobs),
        "benchmark": run(bench, args.jobs),
    }
    if args.cache:
        report["cache"] = run(cached(set(origins) | set(bench)), args.jobs)
    if args.columns:
        report["columns"] = columns()
    Path("/tmp/wave2a_workbook_hits.json").write_text(json.dumps(report, indent=2))


def columns():
    import duckdb
    import numpy as np

    start = time.perf_counter()
    folder = ROOT / "cross_paper_450k" / "prng_corpus"
    path = folder / "columns.bin"
    with path.open("rb") as f:
        magic, version, n, size = struct.unpack("<8sIIQ", f.read(24))
    assert (magic, version) == (b"PRNGCORP", 1)
    index = np.memmap(path, mode="r", dtype="<u8,<u4,<i8,<i4", offset=24, shape=n)
    data = np.memmap(path, mode="r", dtype="<f8", offset=24 + 24 * n, shape=size)
    with duckdb.connect(config={"threads": 4}) as db:
        db.read_parquet(str(folder / "columns_meta.parquet")).create_view("meta")
        total, papers, means = db.execute("""
            select count(*),count(distinct paper_id),
                count(*) filter (where regexp_full_match(lower(trim(header)),'(mean|average|avg)[.]?'))
            from meta""").fetchone()
        assert n == total
        rows = db.execute(
            """
            select paper_id,asset,sheet,col_idx,start_row,length,header,rust_col_idx
            from meta where end_row-start_row+1=length and length<=512 and
            regexp_full_match(lower(trim(header)),?)
            order by paper_id,asset,sheet,start_row,col_idx
            """,
            [rf"baseline|pretreatment|pre-treatment|{TIME.pattern}"],
        ).fetchall()
    groups = defaultdict(dict)
    for paper, asset, sheet, col, r, length, header, i in rows:
        if TRANSFORM.search(sheet):
            continue
        groups[paper, asset, sheet, r, length][col] = time_label(header.strip()), i
    eligible = set()
    scanned = 0
    matched = 0
    hits = []
    known = defaultdict(lambda: defaultdict(list))
    for (paper, asset, sheet, r, length), cols in groups.items():
        for c, (label, i) in cols.items():
            if not label or label[1] != 0:
                continue

            def vector(idx, length=length):
                offset, count, *_ = index[idx]
                assert count == length
                return tuple(data[int(offset) : int(offset) + length].tolist())

            follow = {}
            j = c + 1
            prev = label
            while j in cols:
                t, idx = cols[j]
                if not t or t[1] <= prev[1] or prev[0] not in ("", t[0]):
                    break
                follow[t] = (vector(idx), address(r, j))
                prev = t
                j += 1
            if not follow:
                continue
            baseline = vector(i)
            eligible.add(paper)
            scanned += 1
            matched += sum(
                any(
                    w != (asset, sheet)
                    for w, _, _ in known[paper].get((baseline, t), ())
                )
                for t in follow
            )
            for h in compare(known[paper], (asset, sheet), baseline, follow):
                hits.append(dict(paper=paper, where=(asset, sheet), **h))
    summary = {
        "seconds": time.perf_counter() - start,
        "columns": total,
        "papers": papers,
        "mean_headers": means,
        "time_tables": scanned,
        "eligible_papers": len(eligible),
        "matched_followups_before_context": matched,
        "hits": len(hits),
        "hit_papers": len({h["paper"] for h in hits}),
    }
    print(json.dumps(summary), flush=True)
    return {"summary": summary, "hits": hits}


if __name__ == "__main__":
    main()
