"""Conservative single-cohort consistency checks on structured table rows."""

import math
import re

import pymupdf
from defusedxml import ElementTree as ET
from scipy.special import betaincinv

from ._pdf_safe import MAX_PDF_PAGES, disable_struct_tree, page_stream_safe, shrink_store

METRICS = ("sensitivity", "specificity", "ppv", "npv")
SEG_METRICS = ("dice", "iou", "f1", "precision", "recall")
ALL_TRIGGER_METRICS = (*METRICS, *SEG_METRICS)
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
DASHES = str.maketrans({c: "-" for c in "−–—‐"})
GROUPED = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")
ESTIMATE = re.compile(
    rf"({NUMBER})\s*%?\s*(?:([\[(])\s*({NUMBER})\s*%?\s*(?:-|,|to)\s*({NUMBER})\s*%?\s*([\])]))?",
    re.IGNORECASE,
)


def numeric_text(text):
    text = re.sub(r"(?<=\d)·(?=\d)", ".", text.translate(DASHES))
    return GROUPED.sub(lambda m: m[0].replace(",", ""), text).strip()


def estimate(text, *, point_only_if_equal=False):
    m = ESTIMATE.fullmatch(numeric_text(text))
    if not m:
        return []
    if not m[2]:
        return [m[1]]
    if (m[2], m[5]) not in (("(", ")"), ("[", "]")):
        return []
    if float(m[3]) == float(m[4]):
        # Zero-width bounds do not establish a CI, but a saturated rate
        # can still identify another metric's denominator via Bayes' rule.
        return [m[1]] if point_only_if_equal and float(m[1]) == float(m[3]) else []
    return [m[1], m[3], m[4]]


def ci(p, n, method):
    z = 1.959963984540054
    if method == "clopper_pearson":
        x = round(n * p)
        return (
            float(betaincinv(x, n - x + 1, 0.025)) if x else 0.0,
            float(betaincinv(x + 1, n - x, 0.975)) if x < n else 1.0,
        )
    if method in ("wald", "wald_cc"):
        d = z * math.sqrt(p * (1 - p) / n)
        if method == "wald_cc":
            d += 0.5 / n
        return max(0, p - d), min(1, p + d)
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - d, center + d


def without_level(value):
    return re.sub(
        r"95\s*%\s*(?:ci|confidence interval)\s*[:,]?",
        "",
        numeric_text(value),
        flags=re.IGNORECASE,
    )


RATIO = re.compile(r"\(?\b(\d{1,9})\s*/\s*(\d{1,9})\b\)?")
LEVEL = re.compile(r"95\s*%\s*(?:CI|confidence interval)s?\b", re.IGNORECASE)
TOTAL = re.compile(r"\b(?:n|total|sample size)\s*[=:]\s*(\d{1,9})\b", re.IGNORECASE)


def metric(value, percent=False):
    text = RATIO.sub("", without_level(value))
    nums = estimate(text, point_only_if_equal=True)
    if len(nums) not in (1, 3):
        return
    scale = 100 if percent or "%" in text or float(nums[0]) > 1 else 1
    values = [float(s) / scale for s in nums]
    tol = [0.500001 * 10 ** -len(s.partition(".")[2]) / scale for s in nums]
    if all(0 <= v <= 1 for v in values) and (tol[0] < 0.1 or len(values) == 3):
        return values, tol


def check(row):
    rates = {k: m for k in METRICS if (m := metric(row.get(k, "")))}
    if not rates:
        return

    n, cases, controls = (count(row, k) for k in ("n", "cases", "controls"))
    if n and not cases and controls:
        cases = n - controls
    if cases and not n and controls:
        n = cases + controls
    if "sensitivity" in rates and "specificity" in rates:
        (a, _), (b, _) = rates["sensitivity"], rates["specificity"]
        if len(a) == len(b) == 3 and a[1:] == b[1:] and abs(a[0] - b[0]) > 0.01:
            yield "copied_diagnostic_ci"
    if n and cases and 0 < cases < n and len(rates) == 4:
        controls = n - cases

        def possible(k, size):
            (p, *_), (t, *_) = rates[k]
            return range(
                max(0, math.ceil((p - t) * size)),
                min(size, math.floor((p + t) * size)) + 1,
            )

        def matches(k, a, b):
            (p, *_), (t, *_) = rates[k]
            return b > 0 and abs(a / b - p) <= t

        tp, tn = possible("sensitivity", cases), possible("specificity", controls)
        if len(tp) * len(tn) <= 200000 and not any(
            matches("ppv", x, x + controls - y) and matches("npv", y, y + cases - x)
            for x in tp
            for y in tn
        ):
            yield "infeasible_confusion_matrix"
    # Only use explicit case quantiles, test direction and cutoff.
    quantiles = list(map(float, estimate(row.get("case iqr", ""))))
    cutoff = re.fullmatch(
        r"(>=|≤|≥|<=|>|<)\s*(" + NUMBER + ")", numeric_text(row.get("cutoff", ""))
    )
    if (
        cutoff
        and "sensitivity" in rates
        and len(quantiles) == 3
        and cases
        and cases >= 20
    ):
        med, q1, q3 = quantiles
        if not q1 <= med <= q3:
            return
        p, t = (x[0] for x in rates["sensitivity"])
        threshold = float(cutoff[2])
        above = cutoff[1][0] in ">≥"
        for q, bound in zip((q1, med, q3), (0.25, 0.5, 0.75)):
            if (threshold > q if above else threshold < q) and p - t > (
                1 - bound if above else bound
            ) + 1 / cases:
                yield "case_quantile_sensitivity_bound"
                break


def header(s):
    s = " ".join((s or "").lower().split())
    if re.search(r"balanced|auc|auroc|youden|kappa|κ|area under", s):
        return s
    if LEVEL.fullmatch(s.strip("()[]")):
        return "ci"
    if s in ("case median (iqr)", "cases median (iqr)"):
        return "case iqr"
    s = TOTAL.sub("", numeric_text(s))
    s = LEVEL.sub("", s)
    s = re.sub(r"\s*\((ppv|npv)\)", "", s)
    s = re.sub(r"\s*\(n\)", " n", s).strip(" ,()[]%.*")
    s = re.sub(r"^(true|false) (positive|negative)s?$", lambda m: m[1][0] + m[2][0], s)
    return {
        "sens": "sensitivity",
        "spec": "specificity",
        "acc": "accuracy",
        "diagnostic accuracy": "accuracy",
        "overall accuracy": "accuracy",
        "correctly classified instances": "accuracy",
        "sample size": "n",
        "patients": "n",
        "total patients": "n",
        "patients n": "n",
        "total sample size": "n",
        "cohort total": "n",
        "total": "n",
        "total n": "n",
        "n total": "n",
        "n positive": "cases",
        "positive": "cases",
        "n negative": "controls",
        "negative": "controls",
        "positive predictive value": "ppv",
        "negative predictive value": "npv",
        "threshold": "cutoff",
        "cut-off": "cutoff",
        "dsc": "dice",
        "mdice": "dice",
        "mean dice": "dice",
        "dice score": "dice",
        "dice coefficient": "dice",
        "dice similarity": "dice",
        "dice similarity coefficient": "dice",
        "miou": "iou",
        "mean iou": "iou",
        "jaccard": "iou",
        "jaccard index": "iou",
        "intersection over union": "iou",
        "f1-score": "f1",
        "f1 score": "f1",
        "f-1": "f1",
        "f-1 score": "f1",
        "f-score": "f1",
        "f-measure": "f1",
        "macro f1": "f1",
        "macro-f1": "f1",
        "weighted f1": "f1",
        "prec": "precision",
        "rec": "recall",
    }.get(s, s)


def tables(path):
    if path.suffix.lower() == ".pdf":
        try:
            with pymupdf.open(path) as doc:
                disable_struct_tree(doc)
                for i in range(min(len(doc), MAX_PDF_PAGES)):
                    page = doc[i]
                    if not page_stream_safe(page):
                        continue
                    if not re.search(
                        "sensitivity|specificity|PPV|NPV|Dice|IoU|Jaccard|F1",
                        page.get_text(),
                        re.IGNORECASE,
                    ):
                        continue
                    for table in page.find_tables().tables:
                        yield i + 1, table.extract(), ""
        finally:
            shrink_store()
    else:
        root = ET.parse(path).getroot()
        if root.find(".//{*}table") is None:
            return
        captions = {}
        for wrap in root.findall(".//{*}table-wrap"):
            notes = " ".join(
                " ".join(c.itertext())
                for c in wrap
                if c.tag.split("}")[-1] in ("caption", "table-wrap-foot")
            )
            for table in wrap.findall(".//{*}table"):
                captions[table] = notes
        # An inline JATS table may define its confidence level in the
        # enclosing results paragraph, outside the table-wrap.
        for paragraph in root.findall(".//{*}p"):
            for wrap in paragraph.findall("{*}table-wrap"):
                prose = " ".join(
                    [paragraph.text or "", *(child.tail or "" for child in paragraph)]
                )
                if LEVEL.search(prose) and re.search(
                    r"(?i)\b(sensitivity|specificity|ppv|npv)\b", prose
                ):
                    for table in wrap.findall(".//{*}table"):
                        captions[table] += " 95% CI"
        previous = {}
        for i, table in enumerate(root.findall(".//{*}table"), 1):
            cells = [
                [c for c in tr if c.tag.split("}")[-1] in ("td", "th")]
                for tr in table.findall(".//{*}tr")
            ]
            rows = [
                [" ".join("".join(c.itertext()).split()) for c in tr] for tr in cells
            ]
            caption = (
                captions.get(table, "")
                + " "
                + " ".join(
                    text
                    for cap in table.findall("{*}caption")
                    for text in cap.itertext()
                )
            )
            totals = cohort_sizes(rows, cells)
            yield i, cohort_rows(rows, previous), caption
            previous = totals


def cohort_label(text):
    return TOTAL.sub("", numeric_text(text)).strip(" *()†‡").casefold()


def cohort_sizes(rows, cells):
    """Only carry explicit named cohort sizes to the immediately following table."""
    sizes = {}

    def record(label, n):
        key = cohort_label(label)
        if key:
            sizes[key] = n if sizes.get(key, n) == n else None

    for row in rows[:3]:
        for label in row:
            if match := TOTAL.search(numeric_text(label)):
                record(label, int(match[1]))
    for i, row in enumerate(rows):
        if not row or not re.fullmatch(
            r"(?i)(?:no\. of |number of |total )(?:exams|patients|participants|subjects)",
            row[0],
        ):
            continue
        # In a grouped demographic header, use only the test split for
        # training/validation/test cohorts. Other sites have their own column.
        for j, labels in enumerate(rows[: min(i, 4)]):
            if len(labels) != len(row) - 1 or not any(
                label.lower() == "test" for label in labels
            ):
                continue
            groups = []
            if j:
                for cell, label in zip(cells[j - 1], rows[j - 1]):
                    span = cell.get("colspan", "1")
                    if not re.fullmatch(r"[1-9]\d{0,2}", span):
                        break
                    groups.extend([label] * min(int(span), len(row)))
                    if len(groups) >= len(row):
                        break
            for k, (label, value) in enumerate(zip(labels, row[1:])):
                if label.casefold() in ("training", "validation", "total"):
                    continue
                if label.casefold() == "test":
                    if k >= len(groups):
                        continue
                    label = groups[k]
                if re.fullmatch(r"\d{1,9}", numeric_text(value)):
                    record(label, int(numeric_text(value)))
    return sizes


def cohort_rows(rows, sizes):
    # Transpose metric-by-arm rows. Require the complete, unambiguous set of
    # arm names. Never copy a grand total or a partial name match.
    if len(rows) < 2:
        return rows
    if (
        len(rows[0]) >= 3
        and all(len(r) == len(rows[0]) for r in rows)
        and all(header(r[0]) in METRICS for r in rows[1:])
    ):
        arms = rows[0][1:]
        explicit = [TOTAL.findall(numeric_text(a)) for a in arms]
        if any(explicit):
            if not all(len(ns) == 1 for ns in explicit):
                return rows
            return [rows[0], *rows[1:], ["N", *(ns[0] for ns in explicit)]]
        if all(sizes.get(cohort_label(a)) for a in arms):
            return [
                ["Cohort", *arms],
                *rows[1:],
                ["N", *(str(sizes[cohort_label(a)]) for a in arms)],
            ]
    # Repeated metric blocks under a row-spanning cutoff, with one column
    # per cohort. Keep the cutoff and arm on every reconstructed row.
    if len(rows) < 4 or not rows[0] or "cutoff" not in header(rows[0][0]):
        return rows
    arms = rows[1]
    if len(arms) < 2 or not all(sizes.get(cohort_label(a)) for a in arms):
        return rows
    groups = {}
    cutoff = None
    for row in rows[2:]:
        if len(row) == len(arms) + 2:
            cutoff = row[0]
        if not cutoff or len(row) not in (len(arms) + 1, len(arms) + 2):
            continue
        key = header(row[-len(arms) - 1])
        if key not in METRICS:
            continue
        if key in groups.setdefault(cutoff, {}):
            return rows
        groups[cutoff][key] = row[-len(arms) :]
    result = [["Cohort", "Cutoff", "N", *METRICS]]
    for cutoff, block in groups.items():
        if all(k in block for k in METRICS):
            for j, arm in enumerate(arms):
                result.append(
                    [
                        arm,
                        cutoff,
                        str(sizes[cohort_label(arm)]),
                        *(block[k][j] for k in METRICS),
                    ]
                )
    return result if len(result) > 1 else rows


def accuracy(row, headers):
    names = ("sensitivity", "specificity", "accuracy")
    points = {}
    scales = set()
    for name in names:
        text = without_level(row.get(name, ""))
        ratio = RATIO.search(text)
        if ratio:
            text = RATIO.sub("", text)
        tokens = estimate(text)
        if not tokens:
            return
        value = float(tokens[0])
        percent = "%" in text or "%" in LEVEL.sub("", headers[name])
        if percent or value > 1:
            scales.add(100)
        elif value != 0:
            scales.add(1)
        if ratio:
            den = int(ratio[2])
            scale = 100 if percent or value > 1 else 1
            if (
                not den
                or int(ratio[1]) > den
                or abs(int(ratio[1]) / den * scale - value)
                > 0.500001 * 10 ** -len(tokens[0].partition(".")[2])
            ):
                return
        if not 0 <= value <= 100:
            return
        if len(tokens) == 3:
            lo, hi = map(float, tokens[1:])
            if not 0 <= lo <= value <= hi <= (100 if percent or value > 1 else 1):
                return
        points[name] = value
    if len(scales) != 1:
        return
    if 1 in scales:
        points = {k: v * 100 for k, v in points.items()}
    a, b, c = points.values()
    margin = max(c - max(a, b), min(a, b) - c)
    if margin > 0.5 + 1e-10:
        return dict(rule="accuracy_outside_sens_spec", **points, margin_pp=margin)


def count(row, key):
    value = numeric_text(row.get(key, ""))
    if re.fullmatch(r"\d{1,9}", value):
        return int(value)


# Numerator and the other member of each conditional denominator.
CELLS = {
    "sensitivity": ("tp", "fn"),
    "specificity": ("tn", "fp"),
    "ppv": ("tp", "fp"),
    "npv": ("tn", "fn"),
}


def subgroup(row, rates, key, n):
    x, y = (count(row, c) for c in CELLS[key])
    if x is not None and y is not None:
        return x + y, x, "confusion_matrix"
    ratio = RATIO.search(row[key])
    if ratio:
        return int(ratio[2]), int(ratio[1]), "fraction"
    den = count(row, key + " n")
    if den is not None:
        return den, None, "column"

    sens, spec, ppv, npv = (rates[k][0][0] if k in rates else None for k in METRICS)
    cases, controls = count(row, "cases"), count(row, "controls")
    source = "cases"
    if cases is None and controls is not None:
        cases = n - controls
    if cases is None:
        if prev := rates.get("prevalence"):
            source = "prevalence"
            cases = n * prev[0][0]
        else:
            # Solve Bayes' rule for prevalence, or for the predicted-positive
            # share if sensitivity or specificity is missing.
            source = "algebra"
            if None not in (sens, spec, ppv) and (spec < 1 or ppv < 1):
                a, b = ppv * (1 - spec), sens * (1 - ppv)
            elif None not in (sens, spec, npv):
                a, b = spec * (1 - npv), npv * (1 - sens)
            elif None not in (ppv, npv) and (sens is not None or spec is not None):
                if sens is not None:
                    a, b = sens * (1 - npv), ppv * (1 - sens)
                else:
                    a, b = npv * (1 - spec), spec * (1 - ppv)
                if a + b <= 0:
                    return
                positive = n * a / (a + b)
                cases = ppv * positive + (1 - npv) * (n - positive)
                if key in ("ppv", "npv"):
                    return (
                        round(positive if key == "ppv" else n - positive),
                        None,
                        source,
                    )
            else:
                return
            if cases is None and a + b > 0:
                cases = n * a / (a + b)
    if cases is None or not 0 < cases < n:
        return
    if key in ("sensitivity", "specificity"):
        return round(cases if key == "sensitivity" else n - cases), None, source
    if sens is not None and spec is not None:
        positive = cases * sens + (n - cases) * (1 - spec)
    elif key == "ppv" and sens is not None and ppv:
        positive = cases * sens / ppv
    elif key == "npv" and spec is not None and npv:
        positive = n - (n - cases) * spec / npv
    else:
        return
    return round(positive if key == "ppv" else n - positive), None, source


def full_cohort(row, headers, caption):
    rates = {
        k: m
        for k in (*METRICS, "prevalence")
        if k in row and (m := metric(row[k], "%" in LEVEL.sub("", headers[k])))
    }
    if not any(len(v) == 3 for v, _ in rates.values()):
        return
    counts = [count(row, k) for k in ("tp", "fp", "fn", "tn")]
    cases, controls = count(row, "cases"), count(row, "controls")
    totals = {count(row, "n")} if "n" in row else set()
    if None not in counts:
        totals.add(sum(counts))
    if cases is not None and controls is not None:
        totals.add(cases + controls)
    if not totals:
        context = numeric_text(" ".join([caption, *headers.values()]))
        totals = {int(t) for t in TOTAL.findall(context)}
        if not totals:
            totals = {
                int(t)
                for t in re.findall(
                    r"(?i)\b(\d{2,9})\s+(?:patients|participants|subjects|individuals)\b",
                    context,
                )
            }
    if len(totals) != 1 or None in totals:
        return
    n = totals.pop()
    if n < 30:
        return
    for key, (values, tol) in rates.items():
        if (
            key not in METRICS
            or len(values) != 3
            or not LEVEL.search(" ".join([headers[key], row[key], caption]))
        ):
            continue
        p, lo, hi = values
        if not lo <= p <= hi or not lo < hi:
            continue
        info = subgroup(row, rates, key, n)
        if not info:
            continue
        den, successes, source = info
        if not 0 < den <= 0.6 * n:
            continue
        if successes is not None:
            if successes > den or abs(successes / den - p) > tol[0]:
                continue
            p = successes / den
        best = None
        for method in ("wald", "wald_cc", "wilson", "clopper_pearson"):
            full = ci(p, n, method)
            error = max(abs(full[0] - lo), abs(full[1] - hi))
            if error > 0.0025 + 1e-12 or (best and best[0] <= error):
                continue
            true = ci(p, den, method)
            width = true[1] - true[0]
            if width < hi - lo + 0.01 - 1e-12:
                continue
            best = (
                error,
                {
                    "rule": "diagnostic_ci_full_n",
                    "metric": key,
                    "method": method,
                    "n": n,
                    "subgroup_n": den,
                    "denominator_source": source,
                    "proportion": p,
                    "published_ci": [lo, hi],
                    "full_n_ci": full,
                    "subgroup_ci": true,
                    "width_ratio": width / (hi - lo),
                },
            )
        if best:
            yield best[1]


def seg_and_f1_checks(row, headers):
    """Deterministic inequalities that hold even under macro/weighted averaging."""
    def parse(k):
        if k not in row or not row[k]:
            return None
        return metric(row[k], "%" in LEVEL.sub("", headers.get(k, "")))

    dice_m, iou_m = parse("dice"), parse("iou")
    if dice_m and iou_m:
        dice, dtol = dice_m[0][0], dice_m[1][0]
        iou, itol = iou_m[0][0], iou_m[1][0]
        # Pointwise Dice = 2*IoU/(1+IoU) >= IoU on [0,1], so even macro mDice >= mIoU always.
        if iou - itol > dice + dtol + 0.005:
            yield {
                "rule": "iou_exceeds_dice",
                "iou": round(iou, 6),
                "dice": round(dice, 6),
                "gap": round(iou - dice, 6),
            }

    f1_m = parse("f1")
    prec_m = parse("precision") or parse("ppv")
    rec_m = parse("recall") or parse("sensitivity")
    if f1_m and prec_m and rec_m:
        f1, ftol = f1_m[0][0], f1_m[1][0]
        p = min(1.0, prec_m[0][0] + prec_m[1][0])
        r = min(1.0, rec_m[0][0] + rec_m[1][0])
        # By concavity of harmonic mean (Jensen), micro, macro, and weighted F1 <= 2PR/(P+R).
        upper = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        if f1 - ftol > upper + 0.01:
            yield {
                "rule": "f1_exceeds_harmonic_bound",
                "f1": round(f1, 6),
                "precision": round(prec_m[0][0], 6),
                "recall": round(rec_m[0][0], 6),
                "upper_bound": round(upper, 6),
                "gap": round(f1 - upper, 6),
            }


def scan(path, *, segmentation_only=False):
    hits = []
    for idx, rows, caption in tables(path):
        if not rows:
            continue
        if len(rows) > 1 and len(rows[0]) == 1 and len(rows[1]) > 1:
            caption += " " + (rows.pop(0)[0] or "")
        if not set(map(header, rows[0])).intersection(ALL_TRIGGER_METRICS):
            rows = list(zip(*rows))
        if not rows:
            continue
        keys = list(map(header, rows[0]))
        headers = {k: v or "" for k, v in zip(keys, rows[0])}
        if not set(keys).intersection(ALL_TRIGGER_METRICS) or any(
            keys.count(k) > 1
            for k in (
                *ALL_TRIGGER_METRICS,
                "n",
                "cases",
                "controls",
                "tp",
                "fp",
                "tn",
                "fn",
                "prevalence",
                "accuracy",
            )
        ):
            continue
        for i, k in enumerate(keys[:-1]):
            if k in METRICS and keys[i + 1] == "ci":
                headers[k] += " " + rows[0][i + 1]
        matches = []
        distinct = set()
        for number, values in enumerate(rows[1:], 2):
            if len(values) != len(keys):
                continue
            row = {k: (v or "").strip() for k, v in zip(keys, values)}
            for i, k in enumerate(keys[:-1]):
                if k in METRICS and keys[i + 1] == "ci":
                    bounds = (values[i + 1] or "").strip().strip("()[]")
                    row[k] += f" ({bounds})"
            evidence = {
                "asset": path.name,
                "table_or_page": idx,
                "row_number": number,
                "row": row,
            }
            if not segmentation_only:
                for rule in check(row):
                    hits.append(dict(evidence, rule=rule))
            for hit in seg_and_f1_checks(row, headers):
                hits.append(dict(evidence, **hit))
            if segmentation_only:
                continue
            if hit := accuracy(row, headers):
                hits.append(dict(evidence, **hit))
            if tuple(values) in distinct:
                continue
            candidates = list(full_cohort(row, headers, caption))
            if candidates:
                distinct.add(tuple(values))
                matches.extend(
                    dict(evidence, caption=caption.strip()[:500], **hit)
                    for hit in candidates
                )
        if len(distinct) >= 2:
            hits.extend(matches)
    return hits
