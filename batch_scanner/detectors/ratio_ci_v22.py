"""Ratio meta-analyses whose abstract CIs are symmetric on the raw scale.

A pooled HR, OR or RR should have a 95% CI that is symmetric around its log. One
that is symmetric around the ratio itself suggests that the ratios were pooled, or
the interval was built, without taking logs. Only the printed numbers are needed.

A hit concerns the interval. Whether a conclusion changes needs study-level data.
"""

import math
import re
from itertools import islice
from pathlib import Path

from batch_scanner import safe_etree as et

MODULE = "ratio_ci_v22"
RULE = "ratio_ci_symmetric_on_raw_scale"
V22_RULES = {RULE}

NUM = r"(\d*\.\d+|\d+)"
# Abbreviations are case-sensitive, so the conjunction "or" is not an odds ratio.
ESTIMATE = re.compile(
    r"\b([aA]?HR|[aA]?OR|[aA]?RR|IRR|SHR|(?i:hazard ratio|risk ratio|odds ratio|relative risk|rate ratio))\b"
    rf"[^0-9(\[]{{0,25}}[=:,]?\s*{NUM}\s*[(\[;,]\s*"
    r"(?:95\s*%?\s*(?i:CI|confidence interval|CrI)[,:=\s]*)?"
    rf"{NUM}\s*(?:-|–|—|to|,)\s*{NUM}"
)
META = re.compile(r"meta-?\s?analy|pooled|systematic review", re.IGNORECASE)
# These report quantities whose intervals are correctly symmetric.
EXCLUDE = re.compile(
    r"\blog[- ]?(?:transformed )?\(?(?:odds|risk|hazard|OR|RR|HR)\b"
    r"|\bln ?\(?(?:OR|RR|HR)\b|surroga|copula|global odds",
    re.IGNORECASE,
)


def check(estimate, lower, upper):
    """Return whether only raw-scale symmetry fits the rounding, or None if unusable."""
    x, lo, hi = map(float, (estimate, lower, upper))
    if not 0 < lo < x < hi or hi > 50:
        return None
    places = max(len(s.partition(".")[2]) for s in (estimate, lower, upper))
    u = 0.5 * 10**-places
    if abs(lo + hi - 2 * x) > 2 * u + 1e-9:
        return False
    # The rounding box is monotone in each value, so its corners bound the asymmetry.
    if min(x, lo) <= u:
        return False
    least = math.log(hi - u) + math.log(lo - u) - 2 * math.log(x + u)
    most = math.log(hi + u) + math.log(lo + u) - 2 * math.log(x - u)
    return not least <= 0 <= most


def scan_text(title, abstract):
    text = f"{title}. {abstract}"
    if not META.search(text) or EXCLUDE.search(text):
        return None
    seen = {}
    for m in ESTIMATE.finditer(abstract):
        flagged = check(*m.group(2, 3, 4))
        if flagged is not None:
            seen.setdefault(m.group(2, 3, 4), (flagged, m))
    hits = [m for flagged, m in seen.values() if flagged]
    if len(hits) < 2 or 2 * len(hits) < len(seen):
        return None
    return {
        "estimates_parsed": len(seen),
        "estimates_flagged": len(hits),
        "flagged": [
            {
                "measure": m[1],
                "estimate": m[2],
                "ci": [m[3], m[4]],
                "text": abstract[max(0, m.start() - 60) : m.end() + 20],
            }
            for m in hits[:20]
        ],
    }


def plain(node):
    # Join with spaces, so a section title does not run into the first word after it.
    return " ".join(" ".join(node.itertext()).split()) if node is not None else ""


def scan_xml(path):
    root = et.parse(path).getroot()
    meta = root.find(".//{*}front/{*}article-meta")
    if meta is None:
        return None
    abstracts = [plain(a) for a in meta.findall("{*}abstract")]
    return scan_text(
        plain(meta.find("{*}title-group/{*}article-title")), " ".join(abstracts)
    )


def scan_paper(xml_paths=()) -> list[dict]:
    hits = []
    for file in islice(xml_paths, 32):
        path = Path(file)
        try:
            evidence = scan_xml(path) if path.stat().st_size <= 25_000_000 else None
        except (OSError, ValueError, et.ParseError):
            continue
        if evidence:
            hits.append(
                {
                    "rule": RULE,
                    "module": MODULE,
                    "tier": "high",
                    "score": 0.9,
                    "file": path.name,
                    "asset": path.name,
                    "summary": "Pooled ratio CIs are symmetric on the raw scale and "
                    "cannot be symmetric on the log scale.",
                    "evidence": evidence,
                }
            )
    return hits
