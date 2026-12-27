from __future__ import annotations

import math
import re
from pathlib import Path

import pymupdf as fitz
import numpy as np
from scipy.stats import chi2

from . import km_step_lattice as lattice

V17_RULES = {"km_reconstructed_hr_mismatch"}

NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
HR_RX = re.compile(
    rf"\b(?:HR|hazard ratio)\b(?:\s+for\s+[^;,():=]{{1,45}})?\s*[,=:]?\s*({NUMBER})"
    rf"\s*[,;(\[]*\s*95\s*%\s*(?:CI|confidence interval)\s*[,;:=\]]*\s*"
    rf"({NUMBER})\s*(?:to|[-–—−,])\s*({NUMBER})",
    re.IGNORECASE,
)
HR_HEADER_RX = re.compile(
    rf"\b(?:HR|hazard ratio)\s*\(95\s*%\s*(?:CI|confidence interval)\)\s*[:=]?\s*"
    rf"({NUMBER})\s*[(\[]\s*({NUMBER})\s*(?:to|[-–—−,])\s*({NUMBER})",
    re.IGNORECASE,
)
P_AFTER_RX = re.compile(
    rf"\bp\s*([=<>≤≥])\s*({NUMBER})\s*(?:by |from |for |, |\()?\s*(?:the )?log[- ]?rank\b",
    re.IGNORECASE,
)
P_RX = re.compile(
    rf"\blog[- ]?rank\b(?:\s+test)?\s*[,;:(]?\s*p(?:[- ]value)?\s*([=<>≤≥])\s*({NUMBER})",
    re.IGNORECASE,
)
EXCLUDED = re.compile(
    r"\b(?:adjusted|stratified|multivaria\w+|weighted|competing risk|"
    r"propensity|landmark|one[- ]sided|inverse probability)\b",
    re.IGNORECASE,
)


def reconstruct_ipd_guyot(times, surv, n_risk_times, n_risk_counts, arm=0):
    t, s, ticks, counts = (
        np.asarray(a, dtype=float) for a in (times, surv, n_risk_times, n_risk_counts)
    )
    if (
        any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in (t, s, ticks, counts))
        or len(t) != len(s)
        or len(ticks) != len(counts)
        or ticks[0] != 0
        or t[0] < 0
        or np.any(np.diff(t) < 0)
        or np.any(np.diff(ticks) <= 0)
        or np.any(np.diff(counts) > 0)
        or counts[-1] < 0
        or not 0 < counts[0] <= 5_000_000
        or np.any(counts != np.floor(counts))
        or not 0 <= s[-1] <= s[0] <= 1
        or np.any(np.diff(s) > 0)
        or arm not in (0, 1)
    ):
        raise ValueError("Invalid survival curve or risk table")
    counts = counts.astype(int)
    last = np.r_[t[1:] != t[:-1], True]
    ends, levels = t[last], s[last]
    drop = np.diff(levels, prepend=1.0) < 0
    events, levels = ends[drop], levels[drop]
    ipd = []
    km = 1.0
    censored = 0
    for i, (left, n) in enumerate(zip(ticks, counts)):
        tail = i == len(ticks) - 1
        right = max(left, t[-1]) if tail else ticks[i + 1]
        lo, hi = np.searchsorted(events, [left, right])
        if tail:
            hi = len(events)
        num = hi - lo
        removed = int(n if tail else n - counts[i + 1])
        if removed < num:
            raise ValueError("More event steps than departures")
        if tail:
            guess = round(censored * (right - left) / left) if left else 0
        else:
            ratio = levels[hi - 1] / km if num and km else 1.0
            guess = round(n * ratio) - counts[i + 1]
        lower, upper = 0, removed - num
        nc = int(np.clip(guess, lower, upper))
        while True:
            censor_times = np.linspace(left, right, nc + 2)[1:-1]
            before = np.searchsorted(censor_times, events[lo:hi])
            fitted, deaths = km, []
            for j, (when, target) in enumerate(zip(events[lo:hi], levels[lo:hi])):
                at_risk = n - len(deaths) - before[j]
                capacity = min(n - nc, removed - lower) - len(deaths) - (num - j - 1)
                previous = levels[lo + j - 1] if lo + j else 1.0
                max_events = round((n - len(deaths)) * (1 - target / previous))
                estimated = round(at_risk * (1 - target / fitted))
                d = min(capacity, max(1, min(estimated, max_events)))
                fitted *= 1 - d / at_risk
                deaths.extend([when] * d)
            residual = removed - len(deaths) - nc
            if tail or residual == 0:
                break
            if residual > 0:
                lower = nc + 1
                upper = max(upper, lower)
            else:
                upper = nc - 1
            nc = int(np.clip(nc + residual, lower, upper))
        ipd.extend((when, 1, arm) for when in deaths)
        ipd.extend((when, 0, arm) for when in censor_times)
        ipd.extend([(right, 0, arm)] * residual)
        censored += nc
        km = fitted
    return np.asarray(ipd, dtype=float)


def _risk_sets(ipd):
    times, event, arm = np.asarray(ipd, dtype=float).T
    if (
        not np.isfinite(times).all()
        or np.any(times < 0)
        or not np.isin(event, [0, 1]).all()
        or set(arm) != {0, 1}
        or not event.any()
    ):
        raise ValueError("Expected two arms with binary events")
    failures, inverse = np.unique(times[event == 1], return_inverse=True)
    d = np.bincount(inverse).astype(float)
    d1 = np.bincount(inverse, weights=arm[event == 1])
    risks = []
    for k in (0, 1):
        observed = np.sort(times[arm == k])
        risks.append(len(observed) - np.searchsorted(observed, failures))
    return *risks, d, d1


def cox_ph(ipd):
    r0, r1, d, d1 = _risk_sets(ipd)
    beta = 0.0
    for _ in range(50):
        weighted = r1 * math.exp(beta)
        share = weighted / (r0 + weighted)
        score = np.sum(d1 - d * share)
        info = np.sum(d * share * (1 - share))
        if info < 1e-9:
            break
        step = score / info
        beta += float(np.clip(step, -2, 2))
        if abs(step) < 1e-9:
            width = 1.95996398454 / math.sqrt(info)
            return math.exp(beta), math.exp(beta - width), math.exp(beta + width)
    raise ValueError("Cox estimate is not finite")


def logrank(ipd):
    r0, r1, d, d1 = _risk_sets(ipd)
    n = r0 + r1
    variance = np.sum(d * (r0 / n) * (r1 / n) * (n - d) / np.maximum(n - 1, 1))
    if variance <= 0:
        raise ValueError("No informative log-rank events")
    statistic = float(np.sum(d1 - d * r1 / n) ** 2 / variance)
    return statistic, float(chi2.sf(statistic, 1))


def published_claim(text):
    text = " ".join(text.replace("·", ".").split())
    if EXCLUDED.search(text):
        return {}
    hrs = {tuple(map(float, m)) for rx in (HR_RX, HR_HEADER_RX) for m in rx.findall(text)}
    ps = {(op, float(p)) for rx in (P_RX, P_AFTER_RX) for op, p in rx.findall(text)}
    result = {}
    if len(hrs) == 1:
        hr, low, high = hrs.pop()
        if 0 < low <= hr <= high and low < high:
            result.update(hr=hr, ci=[low, high])
    if len(ps) == 1:
        op, p = ps.pop()
        if 0 <= p <= 1:
            result.update(logrank_p=p, p_operator=op)
    return result


def discrepancies(hr, p, claim, *, direction_known=False):
    reasons = []
    if "hr" in claim:
        low, high = claim["ci"]
        if all(
            abs(math.log(value / claim["hr"])) >= 0.25 and not low <= value <= high
            for value in ([hr] if direction_known else [hr, 1 / hr])
        ):
            reasons.append("hr_outside_interval")
    if "logrank_p" in claim:
        op, pub = claim.get("p_operator", "="), claim["logrank_p"]
        small = (op in ("<", "≤", "=") and pub < 0.01) or (op == "<" and pub == 0.01)
        large = (op in (">", "≥", "=") and pub > 0.15) or (op == ">" and pub == 0.15)
        if (small and p > 0.15) or (large and p < 0.01):
            reasons.append("logrank_discordance")
    return reasons


def _vector_arms(panel):
    if (
        len(panel.curves) != 2
        or panel.is_cumulative_incidence
        or any(c.is_ascending for c in panel.curves)
    ):
        return None
    rows = panel.risk_rows
    pairs = lattice._match_lattice_curves_to_risk_rows(panel.curves, rows)
    if not pairs or len({r.arm_label for r in rows}) != 2:
        return None
    arms = []
    for curve, row in sorted(pairs, key=lambda p: rows.index(p[1])):
        other = next(r for r in rows if r != row)
        if lattice._arm_similarity(curve.label, row.arm_label) <= lattice._arm_similarity(
            curve.label, other.arm_label
        ):
            return None
        if curve.s_start < 0.99 or len(curve.drops) < 3:
            return None
        times, surv = [0.0], [1.0]
        for drop in curve.drops:
            if abs(drop.s_before - surv[-1]) > panel.delta_s:
                return None
            times.append(drop.time)
            surv.append(drop.s_after)
        if abs(curve.s_end - surv[-1]) > panel.delta_s:
            return None
        arms.append(
            {
                "label": row.arm_label,
                "times": times + [curve.t_end],
                "surv": surv + [surv[-1]],
                "n_risk_times": row.times,
                "n_risk_counts": row.counts,
            }
        )
    return arms


def scan_paper(pdf_files):
    hits = []
    for pdf_path in list(pdf_files)[:2]:
        path = Path(pdf_path)
        try:
            with fitz.open(path) as doc:
                lattice.disable_struct_tree(doc)
                for idx in range(min(len(doc), lattice.MAX_PDF_PAGES)):
                    page = doc[idx]
                    if not lattice.page_stream_safe(page):
                        continue
                    panels = lattice._extract_lattice_panels_from_page(page, idx + 1, {}, [])
                    for panel in panels:
                        text = panel.panel_text if len(panels) > 1 else page.get_text()
                        if EXCLUDED.search(text) or lattice.DELAYED_ENTRY_RX.search(text):
                            continue
                        claim = published_claim(text)
                        if not claim:
                            continue
                        arms = _vector_arms(panel)
                        if not arms or len(arms) != 2:
                            continue
                        try:
                            data = []
                            for i, a in enumerate(arms):
                                ipd = reconstruct_ipd_guyot(
                                    a["times"], a["surv"], a["n_risk_times"], a["n_risk_counts"], i
                                )
                                times, event, _ = ipd.T
                                exits = np.sort(times)
                                failures, d = np.unique(times[event == 1], return_counts=True)
                                risk = len(times) - np.searchsorted(exits, failures)
                                fit = np.r_[1.0, np.cumprod(1 - d / risk)]
                                t, s = np.asarray(a["times"]), np.asarray(a["surv"])
                                last = np.r_[np.diff(t) > 0, True]
                                err = np.abs(fit[np.searchsorted(failures, t[last], side="right")] - s[last])
                                if np.max(err) > 0.025:
                                    raise ValueError("curve mismatch")
                                data.append(ipd)
                            ipd = np.vstack(data)
                            hr, lo, hi = cox_ph(ipd)
                            stat, p = logrank(ipd)
                            reasons = discrepancies(hr, p, claim, direction_known=False)
                        except Exception:
                            continue
                        if reasons:
                            hits.append(
                                {
                                    "rule": "km_reconstructed_hr_mismatch",
                                    "file": path.name,
                                    "page": idx + 1,
                                    "score": 0.95,
                                    "hr": round(hr, 4),
                                    "ci": [round(lo, 4), round(hi, 4)],
                                    "logrank_chi2": round(stat, 4),
                                    "logrank_p": p,
                                    "events": [int(x[:, 1].sum()) for x in data],
                                    "reasons": reasons,
                                    "published": claim,
                                }
                            )
        except Exception:
            continue
        finally:
            lattice.shrink_store()
    return hits
