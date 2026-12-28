import csv
import io
import itertools
import math
import re
import time
import zipfile
from collections import defaultdict
from contextlib import suppress
from contextvars import ContextVar
from decimal import Decimal
from functools import lru_cache
from itertools import groupby, islice, pairwise
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from openpyxl.formula.translate import Translator
from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter
from PIL import Image
from scipy.stats import chi2, false_discovery_control, ttest_ind_from_stats

from batch_scanner import safe_etree as et

MODULE = "closures_v20"
_NAMES = {
    292: "cross_sheet_repeated_timepoint_consistency",
    291: "hematology_subset_conservation",
    1376: "sd_from_mean_only_and_proportional_clusters",
    1377: "sd_from_mean_only_and_proportional_clusters",
    2451: "longitudinal_fixed_shift_rows",
    1800: "paired_signed_rank_dual_floor",
    2110: "cochran_q_as_i_squared_percent",
    1976: "bh_label_bonferroni_fingerprint",
    2063: "adjusted_column_raw_test_fingerprint",
    560: "gsea_hit_strip_concordance",
}
V20_RULES: set[str] = set(_NAMES.values())
_SUMMARIES = {
    292: "Sheets with identical baselines disagree at a repeated time point.",
    291: "Reported blood cell subsets exceed the total count.",
    1376: "Multiple rows of means and standard deviations are proportional.",
    1377: "Standard deviations follow a fixed multiple of the mean.",
    2451: "Longitudinal measurements repeat with a fixed shift.",
    1800: "The paired Wilcoxon P value falls below both attainable bounds.",
    2110: "Reported I² percentages match Cochran’s Q.",
    1976: "Values labeled Benjamini-Hochberg match Bonferroni adjustment.",
    2063: "The adjusted column matches unadjusted two-sample tests.",
    560: "Two pairs of enrichment plots have concordant hit strips.",
}
_deadline = ContextVar("closures_deadline")


def check_time():
    if time.monotonic() >= _deadline.get():
        raise TimeoutError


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


def xlsx(path, budget):
    with zipfile.ZipFile(path) as z:

        def read(name, limit):
            with z.open(name) as f:
                return f.read(limit)

        if any(
            z.getinfo(n).file_size > 2_000_000
            for n in ("xl/workbook.xml", "xl/_rels/workbook.xml.rels")
        ):
            return
        links = {
            e.get("Id"): e.get("Target")
            for e in et.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        sheets = []
        for s in et.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet"):
            target = links[next(v for k, v in s.items() if k.endswith("}id"))]
            name = target.lstrip("/") if target.startswith("/") else "xl/" + target
            if "worksheets/" in name:
                sheets.append((s.get("name"), name))
                if len(sheets) >= 64:
                    break
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            data = read("xl/sharedStrings.xml", min(4_000_000, budget))
            with suppress(et.ParseError):
                for _, e in et.iterparse(io.BytesIO(data)):
                    if e.tag.endswith("}si"):
                        strings.append(
                            "".join(t.text or "" for t in e.iterfind(".//{*}t")).strip()
                        )
                        e.clear()
                        if len(strings) % 512 == 0:
                            check_time()

        sizes = sorted(z.getinfo(name).file_size for _, name in sheets)
        cap = 0
        for i, size in enumerate(sizes):
            cap = max(32768, min(3000000, budget // (len(sizes) - i)))
            if size > cap:
                break
            budget -= size
        for title, name in sorted(sheets, key=lambda s: not is_legend(s[0])):
            check_time()
            data = read(name, cap)
            cells, formulas, shared = {}, {}, {}
            for i, m in enumerate(CELL.finditer(data)):
                if i % 512 == 0:
                    check_time()
                if i >= 50000:
                    break
                attrs, body = m.groups()
                ref = REF.search(attrs)
                if not ref:
                    continue
                loc = ref[1].decode()
                value = VALUE.search(body)
                v = None
                if b't="inlineStr"' in attrs:
                    v = "".join(
                        et.fromstring(b"<cell>" + body + b"</cell>").itertext()
                    ).strip()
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
                if pos[0] > 10000 or pos[1] > 512:
                    continue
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


def is_legend(title):
    return re.search("overview|legend|contents|^index$", title, re.IGNORECASE)


def sheets(path, budget):
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        yield from xlsx(path, budget)
    elif path.suffix.lower() in (".csv", ".tsv"):
        cells, forms = {}, {}
        with path.open(encoding="utf-8-sig", errors="replace") as f:
            for r, row in enumerate(
                islice(
                    csv.reader(
                        f, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
                    ),
                    2000,
                ),
                1,
            ):
                check_time()
                if len(cells) + len(forms) + min(len(row), 512) > 50000:
                    break
                for c, x in enumerate(row[:512], 1):
                    if x.startswith("="):
                        forms[r, c] = x[1:]
                    elif x.strip():
                        cells[r, c] = scalar(x)
        yield path.stem, cells, forms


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
            check_time()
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
                    "idea": 292,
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
            check_time()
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
                        "idea": 2451,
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
        check_time()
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
        check_time()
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
                        "idea": 291,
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
            check_time()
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
                        "idea": 1377,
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
                        "idea": 1377,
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
                yield {"idea": 1376, "rows": good}


@lru_cache(16384)
def tag(x):
    if MEAN.fullmatch(x):
        return "mean"
    if AXIS.fullmatch(x) or time_label(x):
        return "time"
    if blood_label(x):
        return "blood"


def scan_sheet(where, cells, forms, known):
    tags = defaultdict(list)
    for (r, c), x in cells.items():
        if isinstance(x, str) and len(x) < 120 and (k := tag(x)):
            tags[k].append((r, c, x))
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
            yield from dispersion(cells, forms, addr, tags["mean"], where[1])
        if "blood" in tags:
            for h in blood(cells, addr, tags["blood"]):
                if h["at"] not in violations or len(h["parts"]) > len(
                    violations[h["at"]]["parts"]
                ):
                    violations[h["at"]] = h
    yield from violations.values()


def contexts(root):
    for fig in root.iter("fig"):
        for caption in fig.findall("caption"):
            yield caption, text(fig.find("label"))
    for body in root.iter("body"):
        stack = [body]
        while stack:
            parent = stack.pop()
            for node in parent:
                if node.tag in ("fig", "table-wrap"):
                    continue
                if node.tag == "p" and node.find(".//fig") is None:
                    yield node, text(parent.find("label"))
                stack.append(node)


HEAD = 12
DASH = str.maketrans("−–—‑⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-----0123456789")


def clean(value):
    return " ".join(str(value).translate(DASH).split())


def text(node):
    return clean("".join(node.itertext())) if node is not None else ""


def half(value):
    return float(Decimal(5).scaleb(Decimal(value).as_tuple().exponent - 1))


def signed_rank(root, methods):
    for node, source in contexts(root):
        check_time()
        caption = text(node)
        if "wilcoxon" not in caption.lower():
            continue
        for panel in re.split(r"(?<=\. )(?=[a-z](?:,[a-z])*[,)] )", caption):
            if not re.search(
                r"\b(?:paired Wilcoxon|Wilcoxon (?:matched[- ]pairs? |paired )?(?:signed[- ]rank|paired))\b",
                panel,
                re.IGNORECASE,
            ):
                continue
            if not re.search(
                r"\b(?:two|2)[ -](?:sided|tailed)\b", panel, re.IGNORECASE
            ) or re.search(
                r"(?:one|1)[- ](?:sided|tailed)|unpaired|rank[- ]sum|Mann[- ]Whitney|Monte Carlo|permutation|mid[- ]?p\b|repeated|pooled|multiple (?:measurements|cells)|per (?:mouse|animal|subject|patient|donor)|cells from|measurements from|nested|technical replicates|bootstrap|combined p|adjusted p|corrected p|t[- ]test|anova",
                panel,
                re.IGNORECASE,
            ):
                continue
            sizes = re.findall(
                r"\b(?:n\s*=\s*)?(\d+)\s+(?:independent |paired )?(pairs|patients|participants|subjects|donors|animals|mice|cells|individuals|samples)\b",
                panel,
                re.IGNORECASE,
            )
            if len(sizes) != 1 or len(re.findall(r"\bn\s*=", panel, re.IGNORECASE)) > 1:
                continue
            size, unit = sizes[0]
            n = int(size)
            if not 2 <= n <= 1000:
                continue
            unit = unit.lower()
            units = rf"\b(?:individual |paired |independent )?{unit}\b"
            evidence = re.search(
                units
                + r"(?![^.;]{0,70}\b(?:not|never)\b)[^.;]{0,70}\b(?:unit[s]? of (?:variability|analysis|replication)|independent (?:units|observations|replicates)|paired (?:measurements|observations))\b|\b(?:independent|paired) "
                + unit
                + r"\b",
                methods,
                re.IGNORECASE,
            )
            if not evidence or (
                unit in ("cells", "samples")
                and not re.search("unit|independent", evidence[0], re.IGNORECASE)
            ):
                continue
            exact = 2.0 ** (1 - n)
            normal = math.erfc(math.sqrt(n / 2))
            for m in re.finditer(
                r"\bp\s*([=<≤])\s*((?:\d+\.)?\d+|\.\d+)(?:\s*(?:[×x]\s*10\s*\^?|[eE])\s*([+-]?\d+))?(?![\d.]*\d|\s*[×xEe%])",
                panel,
                re.IGNORECASE,
            ):
                op, v, exp = m.groups()
                e = int(exp or 0)
                if abs(e) > 300:
                    continue
                upper = (float(v) + (half(v) if op == "=" else 0)) * 10.0**e
                if upper < min(exact, normal) or (
                    op == "<" and upper == min(exact, normal)
                ):
                    yield {
                        "idea": 1800,
                        "source": source,
                        "panel": panel,
                        "methods": evidence[0],
                        "n": n,
                        "reported": m[0],
                        "upper": upper,
                        "exact_floor": exact,
                        "normal_floor": normal,
                    }


def xml_rows(table):
    spans = {}
    for tr in table.iter("tr"):
        row = {j: v for j, (v, left) in spans.items()}
        spans = {j: (v, left - 1) for j, (v, left) in spans.items() if left > 1}
        j = 0
        for c in tr:
            if c.tag not in ("td", "th"):
                continue
            while j in row:
                j += 1
            v = text(c)
            for _ in range(min(int(c.get("colspan", "1")), 256)):
                if j >= 512:
                    yield None
                    return
                row[j] = v
                left = int(c.get("rowspan", "1")) - 1
                if left:
                    spans[j] = (v, left)
                j += 1
        if row:
            yield [row.get(j, "") for j in range(max(row) + 1)]


def one(header, pattern):
    cols = [j for j, t in enumerate(header) if re.search(pattern, t, re.IGNORECASE)]
    return cols[0] if len(cols) == 1 else None


BH = r"\b(?:benjamini[ -]+hochberg|BH)\b"
ADJUSTED = r"\b(?:FDR|adjusted[ ._-]*p|adj[ ._-]*p|p[ ._-]*adj(?:ust(?:ed)?)?|padj)\b"
RAW = r"^(?:(?:raw|unadjusted|nominal) )?p(?:[ ._-]?value)?$|^fisher[ ._-]?test$"
I2 = r"^i\s*\^?\s*2(?:\s*\(?%\)?)?$"
K = r"^(?:k|studies|instruments|(?:#|n|no\.?|number of)\s*(?:snps|studies|instruments|variants))$"
HET = r"(?:het(?:erogeneity)?\b.*\bp\b|\bp\b.*\bhet(?:erogeneity)?\b|^p[_ .-]?het$)"
MODEL = r"\bIVW\b|inverse[- ]variance[- ]weighted|meta[- ]analysis"
EXCLUDE = r"egger|meta[- ]regression|residual|alternative estimator|multivariable MR"


def numeric(s):
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except ValueError:
        pass
    return math.nan


def cochran(rows, k, p, i, header, display=None):
    observed = []
    for idx, row in rows:
        if not any(row[j] for j in (k, p, i)):
            continue
        n, prob = numeric(row[k]), numeric(row[p])
        val = row[i]
        percent = val.endswith("%")
        value = numeric(val.rstrip("%"))
        if not (
            n >= 2
            and n.is_integer()
            and 0 < prob < 1
            and value >= 0
            and (percent or "%" in header[i] or value > 1)
        ):
            observed.append(None)
            continue
        tol = (display or {}).get((idx, i), half(val.rstrip("%")))
        observed.append((idx, int(n) - 1, prob, value, tol))
    valid = [r for r in observed if r]
    if len(valid) < 8:
        return
    recovered = chi2.isf([r[2] for r in valid], [r[1] for r in valid])
    matches = []
    for (idx, df, prob, value, tol), q in zip(valid, recovered):
        if q > 0 and math.isclose(value, q, rel_tol=1e-6, abs_tol=tol):
            expected = 100 * max(0, 1 - df / q)
            matches.append(
                {
                    "row": idx,
                    "df": df,
                    "p": prob,
                    "points": value,
                    "q": float(q),
                    "expected": float(expected),
                }
            )
    divergent = [
        r for r in matches if abs(r["expected"] - r["points"]) > 10 or r["points"] > 100
    ]
    if len(matches) >= max(8, 0.9 * len(observed)) and len(divergent) >= 3:
        yield {
            "idea": 2110,
            "rows": len(observed),
            "matches": len(matches),
            "divergent": len(divergent),
            "over_100": sum(r["points"] > 100 for r in matches),
            "examples": divergent[:4],
        }


def bonferroni(rows, p, q):
    tests = {}
    for idx, row in rows:
        if not any(row):
            continue
        key = row[0]
        pair = (row[p], row[q])
        if not key or not all(0 <= numeric(v) <= 1 for v in pair):
            return
        if key in tests and tests[key] != pair:
            return
        tests[key] = pair
    m = len(tests)
    if m < 10:
        return
    bounds = []
    for raw, adj in tests.values():
        vals = []
        for v in (raw, adj):
            x = float(v)
            delta = max(half(v), 2e-14 * x) if v not in ("0", "1") else 0
            vals.extend((max(0, x - delta), min(1, x + delta)))
        bounds.append(vals)
    pl, pu, ql, qu = np.array(bounds).T
    if np.any(np.minimum(1, m * pu) < ql) or np.any(np.minimum(1, m * pl) > qu):
        return
    if len({float(v) for v, _ in tests.values() if 0 < m * float(v) < 1}) < 5:
        return
    lower, upper = map(false_discovery_control, (pl, pu))
    failed = int(np.sum((lower > qu) | (upper < ql)))
    flipped = np.flatnonzero(
        ((upper < 0.05) & (ql >= 0.05)) | ((lower >= 0.05) & (qu < 0.05))
    )
    if failed >= 3 and flipped.size:
        names = list(tests)
        yield {
            "idea": 1976,
            "tests": m,
            "failed": failed,
            "flips": [
                {
                    "id": names[i],
                    "raw": tests[names[i]][0],
                    "reported": tests[names[i]][1],
                    "bh_upper": float(upper[i]),
                }
                for i in flipped
            ],
        }


def raw_tests(rows, q, a, b):
    data = []
    for idx, row in rows:
        values = [row[j] for j in [q, *a, *b]]
        if any(values):
            data.append((idx, [numeric(x) for x in values]))
    if len(data) < 20:
        return
    matrix = np.array([v for _, v in data])
    valid = np.isfinite(matrix).all(axis=1) & (matrix[:, 0] >= 0) & (matrix[:, 0] <= 1)
    if valid.sum() < max(20, 0.95 * len(data)):
        return
    cut = 1 + len(a)
    stats = [
        v
        for block in (matrix[:, 1:cut], matrix[:, cut:])
        for v in (block.mean(axis=1), block.std(axis=1, ddof=1), block.shape[1])
    ]
    for pooled in (False, True):
        probs = ttest_ind_from_stats(*stats, equal_var=pooled).pvalue
        agree = valid & (np.abs(probs - matrix[:, 0]) <= 1e-10)
        interior = (
            agree & (probs > 0) & (probs < 1) & (matrix[:, 0] > 0) & (matrix[:, 0] < 1)
        )
        distinct = len(np.unique(matrix[interior, 0]))
        if distinct < 20 or agree.sum() < 0.95 * len(data):
            continue
        mask = np.isfinite(probs)
        bh = np.full_like(probs, np.nan)
        bh[mask] = false_discovery_control(probs[mask])
        diff = np.flatnonzero(agree & (np.abs(bh - matrix[:, 0]) > 1e-5))
        if len(diff) >= 10:
            yield {
                "idea": 2063,
                "test": "pooled" if pooled else "Welch",
                "rows": len(data),
                "matches": int(agree.sum()),
                "distinct": distinct,
                "bh_diff": len(diff),
                "examples": [
                    {
                        "row": data[i][0],
                        "raw": float(probs[i]),
                        "reported": float(matrix[i, 0]),
                        "bh": float(bh[i]),
                    }
                    for i in diff[:3]
                ],
            }
            return


def layouts(head, title, legend):
    for index, header in enumerate(head):
        check_time()
        context = " ".join(
            [title, legend, *(" ".join(row) for row in head[: index + 1])]
        )
        i, k, p = one(header, I2), one(header, K), one(header, HET)
        if (
            None not in (i, k, p)
            and re.search(MODEL, context, re.IGNORECASE)
            and not re.search(EXCLUDE, context, re.IGNORECASE)
        ):
            yield index, cochran, (k, p, i, header)
        raw = one(header, RAW)
        if (
            raw is not None
            and raw > 0
            and not re.search(
                "selected|filtered|within each|separately|subset|top \\d+|significant only",
                context,
                re.IGNORECASE,
            )
        ):
            adjusted = one(header, BH)
            if adjusted is None and re.search(BH, legend, re.IGNORECASE):
                adjusted = one(header, ADJUSTED)
            if adjusted is not None and adjusted != raw:
                yield index, bonferroni, (raw, adjusted)
        qs = [j for j, v in enumerate(header) if re.search(ADJUSTED, v, re.IGNORECASE)]
        if not qs:
            continue
        runs = [
            list(g)
            for v, g in groupby(range(len(header)), key=header.__getitem__)
            if v and not re.fullmatch(r"[\d.]+", v)
        ]
        blocks = [r for r in runs if len(r) >= 3]
        for a, b in pairwise(blocks):
            if b[0] != a[-1] + 1:
                continue
            nearby = [q for q in qs if 1 <= a[0] - q <= 2 or 1 <= q - b[-1] <= 2]
            if len(nearby) == 1:
                yield index, raw_tests, (nearby[0], a, b)


def scan_table(head, title, legend, load, display=None):
    plans = list(layouts(head, title, legend))
    if not plans:
        return
    rows = load()
    for index, fn, args in plans:
        check_time()
        header = head[index]
        data = (
            (i, row + [""] * max(0, len(header) - len(row)))
            for i, row in enumerate(rows[index + 1 :], index + 2)
        )
        extra = {"display": display} if fn is cochran else {}
        for hit in fn(data, *args, **extra):
            yield dict(
                hit, sheet=title, header_row=index + 1, header=header, legend=legend
            )


def excel_value(cell, display):
    if cell.value is None:
        return ""
    if isinstance(cell.value, (float, int)) and "%" in cell.number_format:
        fmt = re.search(r"0(?:\.(0+))?%", cell.number_format)
        if fmt:
            display[cell.row, cell.column - 1] = 0.5 * 10 ** -len(fmt[1] or "")
        return str(Decimal(str(cell.value)) * 100) + "%"
    return clean(cell.value)


def scan_xml(path):
    with path.open("rb") as stream:
        nodes = et.iterparse(stream, events=("start",))
        _, root = next(nodes)
        for i, _ in enumerate(nodes):
            if i % 1024 == 0:
                check_time()
                if i >= 300_000:
                    return
    methods = " ".join(
        text(p)
        for sec in root.iter("sec")
        if re.search(
            "methods|statistical analysis", text(sec.find("title")), re.IGNORECASE
        )
        for p in sec.iter("p")
    )
    yield from signed_rank(root, methods)
    for t in root.iter("table-wrap"):
        check_time()
        rows = bounded_rows(xml_rows(t))
        if rows:
            yield from scan_table(
                rows[:HEAD],
                text(t.find("label")),
                text(t.find("caption")),
                lambda rows=rows: rows,
            )


def bounded_rows(rows):
    result = []
    total = 0
    for row in rows:
        check_time()
        if row is None:
            return []
        total += len(row)
        if len(row) > 512 or total > 50000 or len(result) >= 10000:
            return []
        result.append(row)
    return result


def scan_book(path, budget, known):
    book = None
    legends = {}
    try:
        for title, cells, forms in sheets(path, budget):
            head = [[] for _ in range(HEAD)]
            for (r, c), v in cells.items():
                if 1 <= r <= HEAD and 1 <= c <= 512:
                    row = head[r - 1]
                    row.extend([""] * (c - len(row)))
                    row[c - 1] = clean(v)
            display = {}

            def load(title=title, display=display):
                nonlocal book
                if path.suffix.lower() in (".csv", ".tsv"):
                    with path.open(encoding="utf-8-sig", errors="replace") as f:
                        return bounded_rows(
                            [clean(v) for v in row]
                            for row in csv.reader(
                                f,
                                delimiter="\t"
                                if path.suffix.lower() == ".tsv"
                                else ",",
                            )
                        )
                if book is None:
                    with zipfile.ZipFile(path) as z:
                        if sum(i.file_size for i in z.infolist()) > 100_000_000 or any(
                            i.file_size > 4_000_000
                            for i in z.infolist()
                            if i.filename in ("xl/styles.xml", "xl/sharedStrings.xml")
                        ):
                            return []
                    book = openpyxl.load_workbook(
                        path, read_only=True, data_only=True, keep_links=False
                    )
                ws = book[title]
                if (ws.max_column or 0) > 512 or (ws.max_row or 0) > 10000:
                    return []
                return bounded_rows(
                    [excel_value(c, display) for c in row] for row in ws.rows
                )

            if is_legend(title):
                for row in load():
                    if row:
                        legends[row[0]] = " ".join(row[1:])
            yield from scan_table(head, title, legends.get(title, ""), load, display)
            for hit in scan_sheet((path.name, title), cells, forms, known):
                yield dict(hit, sheet=title)
    finally:
        if book:
            book.close()


def strips(image):
    b, g, r = cv2.split(image)
    green = cv2.threshold(cv2.subtract(g, cv2.max(r, b)), 14, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(
        cv2.dilate(green, np.ones((3, 5), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    for contour in contours:
        check_time()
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
        check_time()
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
        check_time()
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


def scan_image(path):
    with Image.open(path) as im:
        if im.width * im.height > 8_000_000 or max(im.size) > 5000:
            return
    image = cv2.imread(str(path))
    if image is None:
        return
    bands = list(islice(strips(image), 64))
    for hit in concordance(bands):
        yield dict(hit, idea=560)


def scan_paper(
    xml_paths=(), workbook_paths=(), pdf_paths=(), image_paths=()
) -> list[dict]:
    token = _deadline.set(time.monotonic() + 3.85)
    hits = []
    try:
        known = defaultdict(list)
        books = list(islice(workbook_paths, 32))
        budget = 20_000_000 // max(1, len(books))
        for paths, scan in [
            (xml_paths, scan_xml),
            (books, lambda path: scan_book(path, budget, known)),
            (image_paths, scan_image),
        ]:
            for file in islice(paths, 32):
                check_time()
                path = Path(file)
                try:
                    if path.stat().st_size > 25_000_000:
                        continue
                    for h in scan(path):
                        idea = h["idea"]
                        hits.append(
                            {
                                "rule": _NAMES[idea],
                                "module": MODULE,
                                "tier": "high",
                                "score": 0.98,
                                "file": path.name,
                                "asset": path.name,
                                "summary": _SUMMARIES[idea],
                                "evidence": h,
                            }
                        )
                        if len(hits) >= 64:
                            return hits
                except TimeoutError:
                    raise
                except (
                    Image.DecompressionBombError,
                    OSError,
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    ArithmeticError,
                    zipfile.BadZipFile,
                    et.ParseError,
                    csv.Error,
                    cv2.error,
                ):
                    continue
    except TimeoutError:
        pass
    finally:
        _deadline.reset(token)
    return hits
