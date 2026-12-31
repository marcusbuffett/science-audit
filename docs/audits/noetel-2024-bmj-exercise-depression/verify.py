"""Verify data-entry errors in Noetel et al., BMJ 2024;384:e075847 (exercise for depression).

    uv run --with numpy --with scipy --with pandas --with pyreadr python verify.py
    uv run ... python verify.py --offline              # skip the NCBI source-text checks
    uv run ... python verify.py --write-corrected out.csv

1. Download the authors' analysis file (OSF nzw6u, cleaned_deprex.RDS) and check its SHA-256.
2. Reproduce the published estimates against active controls. The authors fit
   brm(smd | se(smd_se) ~ 1 + trt + (1 | studyID), data = remove_small_arms(d)); this script
   fits the same model by REML with known sampling variances and builds intervals the way the
   paper does (arm interval minus the active-control point estimate).
3. Check the rows below against the text of the source trials (PubMed and PMC via NCBI).
4. Apply only those verified corrections, refit, and recompute the paper's clinical threshold.

Every correction uses the authors' own effect-size formula from calc.Rmd:
    g = (post - pre) / pre_sd * (1 - 3 / (4n - 9)),  se = sqrt(2(1 - r)/n + g^2/(2n)),
    r = 0.18 for clinician ratings and 0.25 for self-report.
"""

import argparse
import hashlib
import html
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

OSF_RDS = "https://osf.io/download/68xnt/"
OSF_SHA256 = "50584b02bee4c8f5a181917cffeb7c0be0b3b213baa2bf085db9bd6546667781"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ACTIVE = ["Educational", "Social", "Social or educational control", "Usual care", "Placebo pill", "Stretching"]
REF = "Active control"
# Abstract and Results of the BMJ paper, effects against active controls.
PUBLISHED = {
    "Dance": (-0.96, -1.36, -0.56),
    "Walking / Jogging": (-0.62, -0.80, -0.45),
    "Yoga": (-0.55, -0.73, -0.36),
    "Cognitive behavioural therapy": (-0.55, -0.75, -0.37),
    "Strength": (-0.49, -0.69, -0.29),
    "Mixed aerobic exercises": (-0.43, -0.61, -0.24),
    "Tai-chi / Qigong": (-0.42, -0.65, -0.21),
    "SSRI": (-0.26, -0.50, -0.01),
}


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "science-audit-verify/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def load_data():
    import pyreadr

    raw = fetch(OSF_RDS)
    digest = hashlib.sha256(raw).hexdigest()
    print(f"OSF cleaned_deprex.RDS sha256 {digest} {'OK' if digest == OSF_SHA256 else 'MISMATCH'}")
    if digest != OSF_SHA256:
        sys.exit("The OSF file changed. Stop and review the new version before using this script.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cleaned_deprex.RDS"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))[None]


def hedges(d, mask, use_mean_diff=False):
    """The authors' calc.Rmd formula, applied to the selected rows."""
    n = d.loc[mask, "n"]
    diff = d.loc[mask, "mean_diff"] if use_mean_diff else d.loc[mask, "mean"] - d.loc[mask, "pre_mean"]
    g = diff / d.loc[mask, "pre_sd"] * (1 - 3 / (4 * n - 9))
    r = np.where(d.loc[mask, "reported"] == "Clinician", 0.18, 0.25)
    d.loc[mask, "smd"] = g
    d.loc[mask, "se_smd"] = np.sqrt(2 * (1 - r) / n + g**2 / (2 * n))
    d.loc[mask, "sd_smd"] = d.loc[mask, "se_smd"] * np.sqrt(n)


def prep(d):
    """Treatment recoding from analysis.Rmd."""
    d = d.copy()
    t = d.trt.str.replace("CBT", "Cognitive behavioural therapy", regex=False)
    t = t.str.replace("Aerobic + Cogitive behavioural therapy", "Aerobic + Cognitive behavioural therapy", regex=False)
    t = t.str.replace("ECT", "Electroconvulsive therapy", regex=False).str.replace(
        "BT", "Behaviour therapy", regex=False
    )
    t = t.str.replace("ACT", "Acceptance and commitment therapy", regex=False)
    t = t.str.replace("No treatment / waitlist control", "Waitlist control", regex=False)
    d["trt"] = t.where(~t.isin(ACTIVE), REF)
    return d


def remove_small_arms(d, threshold=99):
    """analysis.Rmd: keep treatments whose distinct study arms total at least 99 participants."""
    total = (
        d.sort_values("n", ascending=False).drop_duplicates(["trt", "studyID", "weekly_dose"]).groupby("trt").n.sum()
    )
    return d[d.trt.isin(total[total >= threshold].index)]


def fit(d):
    """REML fit of smd ~ 1 + trt + (1 | studyID) with known variances se_smd^2."""
    d = d.dropna(subset=["smd", "se_smd"]).reset_index(drop=True)
    levels = [REF] + sorted(t for t in d.trt.unique() if t != REF)
    X = np.zeros((len(d), len(levels)))
    X[:, 0] = 1
    for j, t in enumerate(levels[1:], 1):
        X[:, j] = (d.trt == t).to_numpy()
    y, v = d.smd.to_numpy(), d.se_smd.to_numpy() ** 2
    codes = pd.factorize(d.studyID)[0]
    groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]

    def solve(tau2):
        A, b, logdet, inv = np.zeros((len(levels),) * 2), np.zeros(len(levels)), 0.0, []
        for ix in groups:
            V = np.diag(v[ix]) + tau2
            Vi = np.linalg.inv(V)
            inv.append(Vi)
            A += X[ix].T @ Vi @ X[ix]
            b += X[ix].T @ Vi @ y[ix]
            logdet += np.linalg.slogdet(V)[1]
        beta = np.linalg.solve(A, b)
        resid = y - X @ beta
        q = sum(resid[ix] @ Vi @ resid[ix] for ix, Vi in zip(groups, inv))
        return beta, A, logdet, q

    def reml(log_tau2):
        _, A, logdet, q = solve(np.exp(log_tau2))
        return 0.5 * (logdet + np.linalg.slogdet(A)[1] + q)

    tau2 = np.exp(minimize_scalar(reml, bounds=(-12, 4), method="bounded").x)
    beta, A, _, _ = solve(tau2)
    C = np.linalg.inv(A)
    rows = {}
    for j, t in enumerate(levels[1:], 1):
        se_level = np.sqrt(C[0, 0] + C[j, j] + 2 * C[0, j])
        level = beta[0] + beta[j]
        rows[t] = {
            "g": beta[j],
            "lo": level - 1.96 * se_level - beta[0],  # paper style: arm interval minus control estimate
            "hi": level + 1.96 * se_level - beta[0],
            "contrast_lo": beta[j] - 1.96 * np.sqrt(C[j, j]),
            "contrast_hi": beta[j] + 1.96 * np.sqrt(C[j, j]),
        }
    return pd.DataFrame(rows).T, float(np.sqrt(tau2)), float(beta[0]), len(d)


def clinical_threshold(d, control_level):
    """get_smcid() and calc_ref_sds() from analysis.Rmd, minus the active-control estimate."""
    ref = d.drop_duplicates(["outcome", "studyID", "sd_smd"]).groupby("outcome").sd_smd.mean()
    by = d.groupby("outcome").smd.agg(["size", "mean", "std"])
    smcid = (by["mean"] - 0.5 * by["std"]) / ref
    ok = smcid.notna()
    return float(np.average(smcid[ok], weights=by["size"][ok]) - control_level)


JOYCE_FULL_SAMPLE = {-3.56: -1.23, -5.05: -2.36, -3.09: -1.01, -5.03: -1.81, -2.10: -0.58, -4.50: -1.60}


def correct(d, look_ahead="ci95", joyce="stated_formula"):
    """Apply only corrections verified against the source trials.

    look_ahead: "ci95" (default), "se" (read the bars as standard errors) or "exclude".
    joyce: "stated_formula" (default, keeps the stored subgroup changes) or "full_sample"
           (uses the full-sample changes from Joyce 2021 Table 2, matching the stored n and baseline).
    """
    d = d.copy()
    log = []
    # Look AHEAD (Wadden 2014): 0.41 and 0.42 are the half-widths of the error bars in Fig 2D.
    # In panel B the same bars are about +/-0.2 BDI points for ~2,150-2,570 people whose BDI SD
    # is 4.7-5.2 (Table 1), which fits 95% confidence intervals. SD = half-width / 1.96 * sqrt(n).
    m = d.studyID.eq("Wadden 2014")
    if look_ahead == "exclude":
        d = d[~m].copy()
        log.append(f"Wadden 2014: {m.sum()} rows excluded")
    else:
        d.loc[m, "pre_sd"] = d.loc[m, "pre_sd"] / (1.96 if look_ahead == "ci95" else 1) * np.sqrt(d.loc[m, "pre_n"])
        hedges(d, m)
        log.append(f"Wadden 2014: {m.sum()} rows, {'95% CI half-width' if look_ahead == 'ci95' else 'SE'} -> SD")
    # Singh 1997 and its 26-month follow-up Singh 2001 report mean +/- SE (same 32 participants).
    m = d.studyID.isin(["Singh 1997", "Singh 2001"])
    d.loc[m, "pre_sd"] = d.loc[m, "pre_sd"] * np.sqrt(d.loc[m, "pre_n"])
    hedges(d, m)
    log.append(f"Singh 1997 + Singh 2001: {m.sum()} rows, SE -> SD; follow-up merged into one study")
    d.loc[d.studyID.eq("Singh 2001"), "studyID"] = "Singh 1997"
    # Duplicate entries of the same trial data under a second study label.
    for dup in ["Singh 1996", "Sims 2005"]:
        log.append(f"{dup}: {d.studyID.eq(dup).sum()} duplicate rows removed")
        d = d[~d.studyID.eq(dup)].copy()
    # Uebelacker 2017 Table 1 baseline QIDS: yoga 12.92 (SD 2.9), HLW 12.81 (SD 2.67).
    m = d.studyID.eq("Uebelacker 2017")
    d.loc[m & d.trt.eq("Yoga"), "pre_sd"] = 2.9
    d.loc[m & ~d.trt.eq("Yoga"), "pre_sd"] = 2.67
    hedges(d, m)
    log.append(f"Uebelacker 2017: {m.sum()} rows, baseline SD from Table 1")
    # Joyce 2021: stored g equals change / SE(change). Apply the stated formula to the stored values.
    m = d.studyID.eq("Joyce 2021")
    if joyce == "full_sample":
        d.loc[m, "mean_diff"] = d.loc[m, "mean_diff"].round(2).map(JOYCE_FULL_SAMPLE)
    hedges(d, m, use_mean_diff=True)
    log.append(
        f"Joyce 2021: {m.sum()} rows, recomputed with the stated formula"
        + (" from full-sample changes" if joyce == "full_sample" else "")
    )
    return d, log


def source_checks():
    def pubmed(pmid):
        return " ".join(fetch(f"{EUTILS}?db=pubmed&id={pmid}&rettype=abstract&retmode=text").decode().split())

    def pmc_tables(pmcid):
        xml = fetch(f"{EUTILS}?db=pmc&id={pmcid}&rettype=xml").decode()
        out = {}
        for block in re.findall(r"<table-wrap\b.*?</table-wrap>", xml, re.DOTALL):
            label = re.sub(r"<[^>]+>", "", (re.findall(r"<label>(.*?)</label>", block) or [""])[0]).strip()
            rows = []
            for tr in re.findall(r"<tr\b.*?</tr>", block, re.DOTALL):
                cells = [
                    html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                    for c in re.findall(r"<t[dh]\b.*?</t[dh]>", tr, re.DOTALL)
                ]
                rows.append(cells)
            out[label] = rows
        return out

    checks = []
    singh97 = pubmed(9008666)
    checks += [
        (f"Singh 1997 abstract has '{s}'", s in singh97)
        for s in [
            "aged 60-84",
            "mean age 71.3 +/- 1.2 yr",
            "21.3 +/- 1.8 to 9.8 +/- 2.4 versus controls 18.4 +/- 1.7 to 13.8 +/- 2",
            "12.3 +/- 0.9 to 5.3 +/- 1.3 versus controls 11.4 +/- 1.0 to 8.9 +/- 1.3",
        ]
    ]
    time.sleep(0.4)
    checks.append(
        (
            "Singh 2001 abstract labels the same age statistic as mean +/- SE",
            "32 subjects (71.3 +/- 1.2 years of age, mean +/- SE)" in pubmed(11487602),
        )
    )
    time.sleep(0.4)
    ueb = pmc_tables(5548599).get("Table 1", [])
    header = next((" ".join(r) for r in ueb if any("Yoga" in c for c in r)), "")
    qids = next((r for r in ueb if r and "Depressive Symptoms (QIDS)" in r[0]), [])
    checks.append(
        (
            "Uebelacker 2017 Table 1 column order is Overall, Yoga, HLW",
            header.find("Overall") < header.find("Yoga") < header.find("HLW"),
        )
    )
    checks.append(
        (
            "Uebelacker 2017 Table 1 QIDS row is 12.87 (2.78), 12.92 (2.9), 12.81 (2.67)",
            qids[1:7] == ["12.87", "2.78", "12.92", "2.9", "12.81", "2.67"],
        )
    )
    time.sleep(0.4)
    joyce = pmc_tables(8184573)
    t2 = [" ".join(r) for r in joyce.get("Table 2.", joyce.get("Table 2", []))]
    for s in [
        "−3.56 [n=41; −5.58, −1.53]",
        "−5.05 [n=37; −7.14, −2.97]",
        "−5.03 [n=30; −7.84, −2.23]",
        "−4.50 [n=18; −8.03, −0.97]",
        "−1.23 [n=125; −2.18, −0.28]",
        "−2.36 [n=108; −3.37, −1.34]",
    ]:
        checks.append((f"Joyce 2021 Table 2 has '{s}'", any(s in r for r in t2)))
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return all(ok for _, ok in checks)


def show_rows(d):
    cols = ["studyID", "trt", "outcome", "pre_n", "n", "pre_mean", "pre_sd", "mean", "mean_diff", "smd"]
    keep = d.studyID.isin(
        [
            "Wadden 2014",
            "Singh 1996",
            "Singh 1997",
            "Singh 2001",
            "Sims 2005",
            "Sims 2009",
            "Uebelacker 2017",
            "Joyce 2021",
        ]
    )
    with pd.option_context("display.width", 200, "display.max_rows", 100, "display.precision", 2):
        print(d.loc[keep, cols].to_string(index=False))


def identical_pairs(d, a, b):
    cols = ["trt", "n", "pre_mean", "pre_sd", "mean", "sd"]
    x = d[d.studyID.eq(a)][cols].round(4).astype(str).agg("|".join, axis=1)
    y = d[d.studyID.eq(b)][cols].round(4).astype(str).agg("|".join, axis=1)
    return len(x), int(x.isin(set(y)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip the NCBI source-text checks")
    ap.add_argument("--write-corrected", help="write the corrected rows as CSV for a brms rerun")
    args = ap.parse_args()

    d = load_data()
    print(f"rows {len(d)}, studies {d.studyID.nunique()}")

    print("\n1. Stored effect sizes versus the authors' own formula (calc.Rmd)")
    chk = d.copy()
    hedges(chk, chk.index == chk.index, use_mean_diff=True)
    bad = (chk.smd - d.smd).abs() > 0.005
    print(f"  {bad.sum()} rows differ by more than 0.005: {sorted(d.loc[bad, 'studyID'].unique())}")
    j = d.studyID.eq("Joyce 2021")
    print("  Joyce 2021 stored g versus change / (95% CI half-width / 1.96) from its Table 2:")
    joyce_se = {
        -3.56: (5.58 - 1.53) / 3.92,
        -5.05: (7.14 - 2.97) / 3.92,
        -3.09: (5.10 - 1.08) / 3.92,
        -5.03: (7.84 - 2.23) / 3.92,
        -2.10: (4.36 - 0.17) / 3.92,
        -4.50: (8.03 - 0.97) / 3.92,
    }
    for _, r in d[j].iterrows():
        se = joyce_se[round(r.mean_diff, 2)]
        print(
            f"    {r.trt:20s} change {r.mean_diff:6.2f}  stored g {r.smd:6.2f}  change/SE*J {r.mean_diff / se * (1 - 3 / (4 * r.n - 9)):6.2f}"
            f"  stated formula {chk.loc[_, 'smd']:6.2f}"
        )

    print("\n2. Rows under review (as stored)")
    show_rows(d)
    for a, b in [("Singh 1996", "Singh 1997"), ("Sims 2005", "Sims 2009")]:
        n, same = identical_pairs(d, a, b)
        print(f"  {a}: {same} of {n} rows identical to {b} (arm, n, baseline and follow-up mean and SD)")
    print(
        "  Singh 1997: an SD of 1.2 years is impossible for ages 60-84 in 32 people (minimum SD for a"
        f" 24-year range is {np.sqrt(2 * 12**2 / 31):.2f}); 1.2 * sqrt(32) = {1.2 * np.sqrt(32):.1f} years is plausible."
    )
    print("  Look AHEAD Table 1: baseline BDI SD 4.9 overall (4.7 DSE, 5.2 ILI); stored baseline SDs 0.41 and 0.42.")

    if not args.offline:
        print("\n3. Source text checks (NCBI)")
        if not source_checks():
            sys.exit("A source check failed.")

    print("\n4. Published versus reproduced versus corrected (Hedges' g against active controls)")
    base, tau0, ctl0, n0 = fit(remove_small_arms(prep(d)))
    fixed_raw, log = correct(d)
    for line in log:
        print("  " + line)
    fixed, tau1, ctl1, n1 = fit(remove_small_arms(prep(fixed_raw)))
    thr0 = clinical_threshold(prep(d), ctl0)
    thr1 = clinical_threshold(prep(fixed_raw), ctl1)
    print(f"  model rows {n0} -> {n1}; between-study SD {tau0:.2f} -> {tau1:.2f}")
    print(f"  paper's clinical threshold against active controls: {thr0:.2f} (published -0.20) -> {thr1:.2f}")
    print(f"  {'arm':32s} {'published':>22s} {'reproduced':>22s} {'corrected':>22s}  meets threshold at worst end")
    fmt = lambda g, lo, hi: f"{g:6.2f} [{lo:5.2f},{hi:5.2f}]"
    for arm, (g, lo, hi) in PUBLISHED.items():
        b, f = base.loc[arm], fixed.loc[arm]
        print(
            f"  {arm:32s} {fmt(g, lo, hi):>22s} {fmt(b.g, b.lo, b.hi):>22s} {fmt(f.g, f.lo, f.hi):>22s}"
            f"  {'yes' if b.hi < thr0 else 'no'} -> {'yes' if f.hi < thr1 else 'no'}"
        )
    worst = max(abs(base.loc[a, k] - v) for a, vals in PUBLISHED.items() for k, v in zip(["g", "lo", "hi"], vals))
    print(f"  largest gap between published and reproduced values: {worst:.2f}")

    print("\n5. Sensitivity of the corrected estimates")
    arms = ["Walking / Jogging", "Yoga", "Strength", "Mixed aerobic exercises", "Tai-chi / Qigong"]
    print(f"  {'variant':44s} " + " ".join(f"{a.split(' ')[0]:>8s}" for a in arms) + "  threshold")
    for label, kw in [
        ("published data", None),
        ("verified corrections (above)", {}),
        ("Look AHEAD bars read as SE", {"look_ahead": "se"}),
        ("Look AHEAD excluded", {"look_ahead": "exclude"}),
        ("Joyce full-sample changes", {"joyce": "full_sample"}),
    ]:
        data = d if kw is None else correct(d, **kw)[0]
        res, _, ctl, _ = fit(remove_small_arms(prep(data)))
        print(
            f"  {label:44s} "
            + " ".join(f"{res.loc[a, 'g']:8.2f}" for a in arms)
            + f"  {clinical_threshold(prep(data), ctl):8.2f}"
        )
    print("  Proper contrast intervals for the corrected data (the paper's construction is wider):")
    for a in arms:
        print(
            f"    {a:28s} {fixed.loc[a, 'g']:6.2f} [{fixed.loc[a, 'contrast_lo']:5.2f}, {fixed.loc[a, 'contrast_hi']:5.2f}]"
        )
    if args.write_corrected:
        fixed_raw.to_csv(args.write_corrected, index=False)
        print(f"  corrected data written to {args.write_corrected}")


if __name__ == "__main__":
    main()
