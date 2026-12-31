import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import groupby, islice, pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl
from lxml import etree as et
from openpyxl.utils import column_index_from_string
from scipy.stats import chi2, false_discovery_control, ttest_ind_from_stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lib.sweep_helpers import parallel

BENCH = Path(__file__).resolve().parents[1] / "data_tmp/shadow_bench_500"
ORIGINS = Path("/tmp/wave2b_origins")
REPLAY = {
    "PMC10250197": 1800,
    "PMC9329233": 1853,
    "PMC9671801": 2110,
    "PMC10803271": 1976,
    "PMC11045775": 2063,
}
RULES = {
    1800: "paired_signed_rank_dual_floor",
    1853: "binary_logit_information_floor",
    2110: "cochran_q_as_i_squared_percent",
    1976: "bh_bonferroni_or_raw_p_fingerprint",
    2063: "bh_bonferroni_or_raw_p_fingerprint",
}
HEAD = 12
DASH = str.maketrans("−–—‑⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-----0123456789")


def clean(value):
    return " ".join(str(value).translate(DASH).split())


def text(node):
    return clean("".join(node.itertext())) if node is not None else ""


def half(value):
    return float(Decimal(5).scaleb(Decimal(value).as_tuple().exponent - 1))


def signed_rank(root, methods, counts):
    for node in root.xpath(
        "//fig/caption | //body//p[not(ancestor::fig or ancestor::table-wrap or .//fig)]"
    ):
        caption = text(node)
        if "wilcoxon" not in caption.lower():
            continue
        counts["wilcoxon_contexts"] += 1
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
                counts["paired_p"] += 1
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
                        "source": text(node.getparent().find("label")),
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


def integer(value):
    return int(value.replace(",", "")) if re.fullmatch(r"\d[\d,]*", value) else None


def logit(tables, methods, counts):
    model = [
        s
        for s in re.split(r"(?<=\.) ", methods)
        if re.search("logistic regression", s, re.IGNORECASE)
    ]
    excluded = r"(?<!un)weighted|sandwich|robust (?:standard|se|variance)|profile likelihood|bootstrap|bayesian|repeated measures|mixed[- ]effects|generalized estimating|without (?:an )?intercept|no intercept|penalized|conditional logistic|cluster[- ]adjusted|firth|prior distribution"
    if (
        not model
        or re.search(excluded, " ".join(model), re.IGNORECASE)
        or re.search(
            r"sandwich|robust (?:standard errors?|SEs?)|profile[- ]likelihood|repeated measures|bootstrap (?:confidence|CI)|cluster[- ]robust|non[- ]?Wald|without (?:an )?intercept",
            methods,
            re.IGNORECASE,
        )
    ):
        return
    counts["logistic_papers"] += 1
    cohorts = defaultdict(set)
    for name, caption, rows in tables:
        h = rows[0]
        cases = one(h, r"\bcases?\b")
        controls = one(h, r"\bcontrols?\b")
        study = one(h, r"^(?:study|cohort)s?$")
        sub = one(h, r"sub[- ]?cohort|ancestry|population")
        if None in (cases, controls, study):
            continue
        for row in rows[1:]:
            if len(row) != len(h):
                continue
            a, b = integer(row[cases]), integer(row[controls])
            if not a or not b:
                continue
            label = row[study].lower()
            group = row[sub].lower() if sub is not None else ""
            cohorts[label].add((group, a + b, name))
            if ":" in group:
                for part in group.split(":"):
                    cohorts[label + " " + part.strip()].add((group, a + b, name))
    for name, caption, rows in tables:
        h = rows[0]
        study = one(h, r"^(?:study|cohort|population)s?$")
        total = one(h, r"^(?:total )?(?:n|sample size|participants)$")
        exposed = one(h, r"^(?:exposed|number exposed)(?: n| \(n\))?$")
        if study is None or re.search(excluded, caption, re.IGNORECASE):
            continue
        context = " ".join(model + [caption])
        wald = bool(
            re.search(
                r"\bWald(?:[- ]type)? (?:95% )?(?:confidence intervals?|CIs?)\b",
                context,
                re.IGNORECASE,
            )
        )
        standard = wald and bool(
            re.search(r"\bunweighted\b", context, re.IGNORECASE)
            and re.search(r"\bindependent\b", context, re.IGNORECASE)
            and re.search(r"\bintercept\b", context, re.IGNORECASE)
        )
        group = ""
        for row in rows[1:]:
            if len(row) != len(h):
                continue
            label = row[study].strip()
            if label and sum(bool(v) for v in row) == 1:
                group = label.lower().strip(": ")
                continue
            if not label or re.search(
                "meta[- ]?analysis|combined|overall|pooled|total|summary",
                label,
                re.IGNORECASE,
            ):
                continue
            if total is not None:
                n = integer(row[total])
                source = name
            else:
                candidates = [
                    (n, s)
                    for g, n, s in cohorts[label.lower()]
                    if not group or group in g
                ]
                if len(candidates) != 1:
                    continue
                ((n, source),) = candidates
            if not n:
                continue
            for j, col in enumerate(h):
                if not (
                    re.search(r"\bOR\b|odds ratio", col, re.IGNORECASE)
                    and re.search(r"95%\s*(?:CI|confidence)", col, re.IGNORECASE)
                ):
                    continue
                if not re.search(
                    r"\b(?:binary|yes vs\.? no|exposed vs\.? unexposed|risk genotype|presence vs\.? absence|(?:top|bottom) \d+(?:\.\d+)?%)",
                    col,
                    re.IGNORECASE,
                ) or re.search(
                    r"per (?:SD|unit|allele|copy)|continuous|dosage|pooled|meta-analysis",
                    col,
                    re.IGNORECASE,
                ):
                    continue
                ci = re.match(
                    r"(\d+(?:\.\d+)?)\s*[\[(]\s*(\d+(?:\.\d+)?)\s*(?:-|to|,)\s*(\d+(?:\.\d+)?)\s*[\])]",
                    row[j],
                )
                if not ci:
                    continue
                estimate, l, u = ci.groups()
                low = float(l) - half(l)
                high = float(u) + half(u)
                if not 0 < low < float(l) < float(estimate) < float(u):
                    continue
                m = (
                    integer(row[exposed])
                    if exposed is not None
                    and sum(
                        bool(re.search(r"\bOR\b|odds ratio", v, re.IGNORECASE))
                        for v in h
                    )
                    == 1
                    else None
                )
                if m is not None and not 0 < m < n:
                    continue
                floor = 2 * math.sqrt(1 / m + 1 / (n - m)) if m else 4 / math.sqrt(n)
                upper = math.log(high / low) / 3.919928
                counts["binary_ci"] += 1
                if upper < 0.95 * floor:
                    yield {
                        "idea": 1853,
                        "source": name,
                        "cohort": label,
                        "group": group,
                        "exposure": col,
                        "n": n,
                        "n_source": source,
                        "m": m,
                        "reported": ci[0],
                        "se_upper": upper,
                        "floor": floor,
                        "strict": standard,
                        "wald": wald,
                        "model": model,
                    }


BH = r"\b(?:benjamini[ -]+hochberg|BH)\b"
ADJUSTED = r"\b(?:FDR|adjusted[ ._-]*p|adj[ ._-]*p|p[ ._-]*adj(?:ust(?:ed)?)?|padj)\b"
RAW = r"^(?:(?:raw|unadjusted|nominal) )?p(?:[ ._-]?value)?$|^fisher[ ._-]?test$"
I2 = r"^i\s*\^?\s*2(?:\s*\(?%\)?)?$"
K = r"^(?:k|studies|instruments|(?:#|n|no\.?|number of)\s*(?:snps|studies|instruments|variants))$"
HET = r"(?:het(?:erogeneity)?\b.*\bp\b|\bp\b.*\bhet(?:erogeneity)?\b|^p[_ .-]?het$)"
MODEL = r"\bIVW\b|inverse[- ]variance[- ]weighted|meta[- ]analysis"
EXCLUDE = r"egger|meta[- ]regression|residual|alternative estimator|multivariable MR"


def number(s):
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except ValueError:
        pass
    return math.nan


def cochran(rows, k, p, i, header, counts, display=None):
    observed = []
    for idx, row in rows:
        if not any(row[j] for j in (k, p, i)):
            continue
        n, prob = number(row[k]), number(row[p])
        val = row[i]
        percent = val.endswith("%")
        value = number(val.rstrip("%"))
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
    counts["heterogeneity_rows"] += len(valid)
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


def bonferroni(rows, p, q, counts):
    tests = {}
    for idx, row in rows:
        if not any(row):
            continue
        key = row[0]
        pair = (row[p], row[q])
        if not key or not all(0 <= number(v) <= 1 for v in pair):
            return
        if key in tests and tests[key] != pair:
            return
        tests[key] = pair
    m = len(tests)
    if m < 10:
        return
    counts["bh_tests"] += m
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


def raw_tests(rows, q, a, b, counts):
    data = []
    for idx, row in rows:
        values = [row[j] for j in [q, *a, *b]]
        if any(values):
            data.append((idx, [number(x) for x in values]))
    if len(data) < 20:
        return
    matrix = np.array([v for _, v in data])
    valid = np.isfinite(matrix).all(axis=1) & (matrix[:, 0] >= 0) & (matrix[:, 0] <= 1)
    counts["replicate_rows"] += int(valid.sum())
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


def scan_table(head, title, legend, load, counts, display=None):
    counts["tables_screened"] += 1
    plans = list(layouts(head, title, legend))
    if not plans:
        return
    rows = list(load())
    for index, fn, args in plans:
        header = head[index]
        data = (
            (i, row + [""] * max(0, len(header) - len(row)))
            for i, row in enumerate(rows[index + 1 :], index + 2)
        )
        counts[fn.__name__ + "_layouts"] += 1
        extra = {"display": display} if fn is cochran else {}
        for hit in fn(data, *args, counts, **extra):
            yield dict(
                hit, sheet=title, header_row=index + 1, header=header, legend=legend
            )


def xlsx_heads(path):
    with ZipFile(path) as z:
        workbook = et.fromstring(z.read("xl/workbook.xml"))
        rels = {
            r.get("Id"): r.get("Target")
            for r in et.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        heads = {}
        refs = defaultdict(list)
        for sheet in workbook.findall(".//{*}sheet"):
            target = rels[next(v for k, v in sheet.attrib.items() if k.endswith("}id"))]
            if "worksheets/" not in target:
                continue
            name = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = heads[sheet.get("name")] = []
            with z.open(name) as f:
                for _, r in et.iterparse(
                    f, events=("end",), tag="{*}row", resolve_entities=False
                ):
                    idx = int(r.get("r", len(rows) + 1))
                    if idx > HEAD:
                        break
                    while len(rows) < idx:
                        rows.append([])
                    row = rows[-1]
                    for c in r.findall("{*}c"):
                        v = c.findtext("{*}v")
                        if v is None and c.get("t") != "inlineStr":
                            continue
                        col = (
                            column_index_from_string(c.get("r").rstrip("0123456789"))
                            - 1
                        )
                        if col >= len(row):
                            row.extend([""] * (col + 1 - len(row)))
                        if c.get("t") == "s":
                            refs[int(v)].append((row, col))
                        elif c.get("t") == "inlineStr":
                            row[col] = text(c)
                        else:
                            row[col] = clean(v)
                    if idx == HEAD:
                        break
        if refs:
            with z.open("xl/sharedStrings.xml") as f:
                for i, (_, s) in enumerate(
                    et.iterparse(
                        f, events=("end",), tag="{*}si", resolve_entities=False
                    )
                ):
                    if i in refs:
                        v = text(s)
                        for row, j in refs.pop(i):
                            row[j] = v
                        if not refs:
                            break
                    s.clear()
        return heads


def excel_value(cell, display):
    if cell.value is None:
        return ""
    if isinstance(cell.value, (float, int)) and "%" in cell.number_format:
        fmt = re.search(r"0(?:\.(0+))?%", cell.number_format)
        if fmt:
            display[cell.row, cell.column - 1] = 0.5 * 10 ** -len(fmt[1] or "")
        return str(Decimal(str(cell.value)) * 100) + "%"
    return clean(cell.value)


def scan_book(path, counts):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", errors="replace") as f:
            rows = ([clean(v) for v in row] for row in csv.reader(f))
            head = list(islice(rows, HEAD))
            counts["sheets"] += 1
            yield from scan_table(
                head,
                path.stem,
                "",
                lambda head=head, rows=rows: head + list(rows),
                counts,
            )
        return
    if path.suffix == ".xls":
        from python_calamine import load_workbook

        with load_workbook(path) as book:
            for title in book.sheet_names:
                rows = (
                    [clean(v) for v in row]
                    for row in book.get_sheet_by_name(title).iter_rows()
                )
                head = list(islice(rows, HEAD))
                counts["sheets"] += 1
                yield from scan_table(
                    head,
                    title,
                    "",
                    lambda head=head, rows=rows: head + list(rows),
                    counts,
                )
        return
    heads = xlsx_heads(path)
    counts["sheets"] += len(heads)
    book = None
    try:
        display = {}

        def load(title):
            nonlocal book
            if book is None:
                book = openpyxl.load_workbook(path, read_only=True, data_only=True)
            display.clear()
            for row in book[title].rows:
                yield [excel_value(c, display) for c in row]

        legends = {}
        for title in heads:
            if re.search("overview|legend|contents|^index$", title, re.IGNORECASE):
                for row in load(title):
                    if row and row[0] in heads:
                        legends[row[0]] = " ".join(row[1:])
        for title, head in heads.items():
            yield from scan_table(
                head,
                title,
                legends.get(title, ""),
                lambda title=title: load(title),
                counts,
                display,
            )
    finally:
        if book:
            book.close()


def scan(folder):
    counts = Counter()
    hits = []
    for path in sorted(folder.iterdir()):
        if path.suffix == ".xml":
            root = et.parse(
                str(path), et.XMLParser(resolve_entities=False, no_network=True)
            )
            methods = " ".join(
                text(p)
                for s in root.iter("sec")
                if re.search(
                    r"methods|statistical analysis",
                    text(s.find("title")),
                    re.IGNORECASE,
                )
                for p in s.iter("p")
            )
            tables = []
            for t in root.iter("table-wrap"):
                rows = list(xml_rows(t))
                if not rows:
                    continue
                title = text(t.find("label"))
                caption = text(t.find("caption"))
                tables.append((title, caption, rows))
                hits.extend(
                    scan_table(
                        rows[:HEAD], title, caption, lambda rows=rows: rows, counts
                    )
                )
            hits.extend(signed_rank(root, methods, counts))
            hits.extend(logit(tables, methods, counts))
            counts["xml"] += 1
        elif path.suffix in (".xlsx", ".xls", ".csv"):
            hits.extend(dict(hit, file=path.name) for hit in scan_book(path, counts))
            counts[path.suffix[1:]] += 1
    return counts, [
        dict(hit, rule=RULES[hit["idea"]], paper=folder.name) for hit in hits
    ]


def run(folders):
    counts = Counter()
    errors = {}
    timings = {}
    hits = []
    for folder, result, error, elapsed in parallel(scan, iter(folders), 4, 4):
        timings[folder.name] = round(elapsed, 4)
        if error:
            errors[folder.name] = error
            print(folder.name, error, flush=True)
        else:
            c, h = result
            if c["xml"] != 1:
                errors[folder.name] = "Expected one XML"
            counts.update(c)
            hits.extend(h)
    return {
        "papers": len(timings),
        "counts": counts,
        "errors": errors,
        "max_seconds": max(timings.values()),
        "slowest": Counter(timings).most_common(5),
    }, hits


def main():
    origins, origin_hits = run(ORIGINS / p for p in REPLAY)
    manifest = json.loads((BENCH / "manifest.json").read_text())
    papers = {row["paper_id"] for row in manifest}
    if len(papers) != 500 or papers.intersection(REPLAY):
        raise ValueError("Expected 500 unique held-out papers")
    bench, hits = run(BENCH / "papers" / p for p in sorted(papers))
    coverage = not bench["errors"] and all(
        bench["counts"][k] == n
        for k, n in {"xml": 500, "xlsx": 440, "xls": 36, "csv": 7}.items()
    )
    replay = {}
    for paper, idea in REPLAY.items():
        matches = [r for r in origin_hits if r["idea"] == idea and r["paper"] == paper]
        replay[paper] = {
            "idea": idea,
            "pass": any(r.get("strict", True) for r in matches),
            "observations": len(matches),
        }
    by_rule = {}
    for rule in sorted(set(RULES.values())):
        matched = {
            r["paper"] for r in hits if r["rule"] == rule and r.get("strict", True)
        }
        passed = all(r["pass"] for r in replay.values() if RULES[r["idea"]] == rule)
        by_rule[rule] = {
            "origin_pass": passed,
            "shadow_papers": sorted(matched),
            "hit_rate": len(matched) / len(papers) if coverage else None,
            "precision": None,
            "reviewed": 0,
            "decision": "needs review"
            if matched and passed and coverage and len(matched) <= 10
            else "do not promote",
        }
    report = {
        "origin_run": origins,
        "origin_replay": replay,
        "origin_caveats": {
            "1853": "The paper reports adjusted logistic models but does not identify model-based Wald intervals. Width comparisons are conditional leads only.",
            "1976": "The workbook overview explicitly labels Table S3 as BH. Flips compare methods at 0.05, independent of any other significance criterion.",
            "2063": "Exact raw-test fingerprint only. Visible rows cannot establish the full correction family or the effect on a published decision.",
        },
        "shadow": bench,
        "complete": coverage,
        "timeout_seconds": 4,
        "header_search_rows": HEAD,
        "rules": by_rule,
        "precision_audit": "No shadow hits to adjudicate. Precision is undefined and the 25% requirement is unverified."
        if coverage and not hits
        else "Manual review required.",
    }
    results = {
        "origins": origin_hits,
        "shadow": [r for r in hits if r.get("strict", True)],
        "conditional_shadow_leads": [r for r in hits if not r.get("strict", True)],
    }
    for name, data in (("hits", results), ("audit", report)):
        Path(f"/tmp/wave2b_stats_{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report, indent=2))
    if not coverage or origins["errors"]:
        raise RuntimeError("Incomplete scan")


if __name__ == "__main__":
    main()
