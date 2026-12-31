# Noetel et al. 2024, BMJ: data entry errors in the exercise for depression network meta-analysis

**Paper.** Noetel M, Sanders T, Gallardo-Gómez D, et al. *Effect of exercise for depression: systematic review and network meta-analysis of randomised controlled trials.* BMJ 2024;384:e075847. [doi:10.1136/bmj-2023-075847](https://doi.org/10.1136/bmj-2023-075847), [PMC10870815](https://pmc.ncbi.nlm.nih.gov/articles/PMC10870815/). Crossref lists 785 citations and OpenAlex 1,250 (checked 2026-12-18).

**Data.** The authors' analysis file `cleaned_deprex.RDS` from [OSF nzw6u](https://osf.io/nzw6u/) ([direct download](https://osf.io/download/68xnt/), SHA-256 `50584b02bee4c8f5a181917cffeb7c0be0b3b213baa2bf085db9bd6546667781`).

**Proposed classification.** `issue_type = miscalculation_or_reporting`, `initial_severity = high`, `conclusion_impact = changes_or_invalidates_outcome` (see [Scope](#scope)). The record for import is [`finding.json`](finding.json).

## Summary

The review standardises each arm's change in depression score by dividing it by that arm's baseline standard deviation (SD). In 34 rows from five trials the dataset holds values that do not match the source trials:

* standard errors (SE) or 95% confidence interval half-widths stored as SDs
* an effect divided by the SE of the change instead of the baseline SD
* a trial entered under two or three study labels

Each SE or interval error inflates that arm's effect by the factor by which the SD is too small, here 2 to 11 times. The four Look AHEAD rows are the four largest effects in the whole dataset, with within-arm Hedges' g of −9.2 to −11.2.

The authors' model reproduces the published estimates to within 0.01. Refitting it with only these verified corrections gives:

* **Yoga** falls from g −0.55 to −0.39. It falls in every sensitivity variant, to between −0.38 and −0.41.
* **Strength training** falls from −0.49 to −0.38.
* **Mixed aerobic exercise** falls from −0.43 to −0.24. This change depends on how the Look AHEAD trial is handled (see [Sensitivity](#sensitivity)).
* **Tai chi or qigong** stays at −0.42.

The conclusion names walking or jogging, yoga and strength training as "more effective than other exercises". With corrected data, yoga no longer ranks above tai chi or qigong in any variant, and strength training does so in only one of four, by 0.02. Exercise as a whole still clearly beats active controls, and walking or jogging remains the strongest common modality.

## Verified errors

| Study label in the dataset | Rows | What the dataset holds | What the source shows |
|---|---|---|---|
| Wadden 2014 (Look AHEAD, *Diabetes Care* 2014;37:1544, [PMC4030096](https://pmc.ncbi.nlm.nih.gov/articles/PMC4030096/)) | 4 | Baseline BDI 13.22 ± **0.41** (n 452) and 14.04 ± **0.42** (n 480). Stored g −9.23, −9.98, −9.65 and −11.22. | These are the error bars of Fig 2D, the subgroup with baseline BDI ≥10, read off the figure. Table 1 gives the baseline BDI SD as 4.9 overall (4.7 and 5.2 by arm). In Fig 2B the same kind of bar is about ±0.2 points for about 2,150 to 2,570 people, which fits a 95% CI and not an SE or SD. Read as 95% CI half-widths, the implied SDs are 4.45 and 4.69. |
| Singh 1997 (*J Gerontol A* 1997;52A:M27, PMID 9008666) | 4 | BDI 21.3 ± 1.8 → 9.8 ± 2.4 and HAM-D 12.3 ± 0.9 → 5.3 ± 1.3 used as SDs. Stored g −6.06 and −7.38 for strength training. | The abstract reports "mean age 71.3 +/- 1.2 yr" for participants aged 60 to 84. An SD of 1.2 years is impossible for that range: the minimum for 32 people spanning 24 years is 3.05. The trial's 2001 report gives the same figure as "71.3 +/- 1.2 years of age, mean +/- SE". The ± values are SEs. |
| Singh 1996 (an earlier 1996 report of the same trial) | 6 | 4 of the 6 rows are identical to Singh 1997: arm, n, and baseline and follow-up mean and SD. | The same 32 participants are entered as a second study. |
| Singh 2001 (*J Gerontol A* 2001;56:M497, PMID 11487602) | 4 | The 20-week and 26-month follow-up, entered as a third study, again with SEs used as SDs. | "We studied 32 subjects (71.3 +/- 1.2 years of age, mean +/- SE)". This is the same trial and the same participants. |
| Sims 2005 (a 2005 record of the same trial, CENTRAL CN-00644785) | 4 | All 4 rows are identical to Sims 2009 (*Int J Geriatr Psychiatry* 2009;24:76). | The Regenerate trial is entered twice. |
| Uebelacker 2017 (*Psychol Med* 2017;47:2130, [PMC5548599](https://pmc.ncbi.nlm.nih.gov/articles/PMC5548599/)) | 6 | Baseline QIDS 12.8 with SD **1.34** for yoga and **0.67** for the education control. Stored g −2.84 to −4.54. | Table 1 gives yoga 12.92 (SD 2.9) and education 12.81 (SD 2.67). The paper reports week-10 changes of −3.93 (SD 3.90) and −3.15 (SD 5.09). Using Table 1 SDs, the arm effects are −1.1 to −1.7. |
| Joyce 2021 (*Arch Phys Med Rehabil*, [PMC8184573](https://pmc.ncbi.nlm.nih.gov/articles/PMC8184573/)) | 6 | Stored g −1.94 to −4.72 for changes of −2.10 to −5.05 on PHQ-8 (baseline SD 5.7 to 6.0). | Each stored value equals the change divided by its SE, which is back-calculated from the 95% CI in Table 2, so all six match exactly. The changes come from the PHQ-8 ≥10 subgroup (n 18 to 41), while the rows carry the full-sample n and baseline. The paper's stated formula gives −0.36 to −0.84. The full-sample changes in the same table (−0.58 to −2.36) give smaller values still. |

Two checks on the authors' own files back this up. First, `calc.Rmd` (dated 2024-02-23) asserts that its formula reproduces the stored effect sizes, but on the posted file the check fails for 17 rows from Joyce 2021, Lavretsky 2022, Ravindran 2021 and Sun 2022b. Second, the May 2024 correction ([bmj.q1024](https://doi.org/10.1136/bmj.q1024)) states that "effects for each arm were instead standardised using the standard deviation at baseline". That correction removed a sentence about a pooled reference SD for each scale. A pooled reference SD would have absorbed most of these slips; an arm's own baseline SD does not.

## Effect on the published results

Hedges' g is shown against active controls. More negative values mean a larger reduction in depression. Intervals use the paper's construction: the arm's 95% interval minus the active-control estimate.

| Arm | Published | Reproduced | Corrected | Lower end meets the paper's clinical threshold |
|---|---|---|---|---|
| Walking or jogging | −0.62 (−0.80, −0.45) | −0.62 (−0.79, −0.46) | −0.57 (−0.71, −0.43) | yes → yes |
| Yoga | −0.55 (−0.73, −0.36) | −0.55 (−0.73, −0.36) | **−0.39 (−0.54, −0.24)** | yes → yes |
| Strength training | −0.49 (−0.69, −0.29) | −0.49 (−0.69, −0.29) | **−0.38 (−0.56, −0.21)** | yes → yes |
| Mixed aerobic exercise | −0.43 (−0.61, −0.24) | −0.43 (−0.61, −0.25) | **−0.24 (−0.38, −0.11)** | **yes → no** |
| Tai chi or qigong | −0.42 (−0.65, −0.21) | −0.42 (−0.64, −0.21) | −0.42 (−0.61, −0.22) | yes → yes |
| Dance | −0.96 (−1.36, −0.56) | −0.96 (−1.36, −0.55) | −0.87 (−1.26, −0.49) | yes → yes |
| CBT | −0.55 (−0.75, −0.37) | −0.55 (−0.74, −0.36) | −0.50 (−0.66, −0.34) | yes → yes |
| SSRI | −0.26 (−0.50, −0.01) | −0.26 (−0.50, −0.02) | −0.20 (−0.42, 0.02) | no → no |

Other quantities in the reproduction:

* **Clinical threshold.** The paper derives its threshold against active controls from the data as half an SD of change (`get_smcid()`), published as −0.20. It reproduces as −0.19 and becomes −0.16 after correction.
* **Heterogeneity.** The between-study SD falls from 1.05 to 0.75.
* **Model rows.** The model uses 740 rows instead of 750.

The reproduction fits the authors' brms model, `smd | se(smd_se) ~ 1 + trt + (1 | studyID)` on `remove_small_arms(d)`, by REML with known variances. It uses the same treatment recoding and the same arm filter. The largest gap from any published point or bound is 0.01.

## Sensitivity

| Variant | Walking | Yoga | Strength | Mixed aerobic | Tai chi | Threshold |
|---|---|---|---|---|---|---|
| Published data | −0.62 | −0.55 | −0.49 | −0.43 | −0.42 | −0.19 |
| Verified corrections | −0.57 | −0.39 | −0.38 | −0.24 | −0.42 | −0.16 |
| Look AHEAD bars read as SE | −0.57 | −0.39 | −0.37 | −0.21 | −0.42 | −0.16 |
| Look AHEAD excluded | −0.59 | −0.41 | −0.44 | −0.40 | −0.42 | −0.20 |
| Joyce full-sample changes | −0.57 | −0.38 | −0.38 | −0.24 | −0.42 | −0.16 |

The yoga result holds in every variant. The mixed aerobic result depends on Look AHEAD. With 932 people at baseline it is by far the largest trial in that arm; the next largest has 55. Entered with its correct SD, its comparison between the lifestyle and education groups is more precise than that of any other mixed aerobic trial, and it shows almost no difference: the arms differ by g −0.01 at year 4 and −0.08 at year 8. The erroneous rows inflated the trial's standard errors about fivefold, so the published model gave that comparison much less weight. If the trial is excluded instead, mixed aerobic stays near −0.40.

## Scope

**Changes.** The review's stated aim was to identify the best exercise dose and modality. Its conclusion names walking or jogging, yoga and strength training as "more effective than other exercises".

* **Ranking.** With the verified corrections, tai chi or qigong (−0.42) ranks above yoga (−0.39 in this fit, −0.38 to −0.41 across variants). It also ranks above strength training in three of the four corrected variants. The exception is the variant that drops Look AHEAD, where strength training is −0.44.
* **Yoga's abstract estimate** falls by about 30%.
* **Mixed aerobic exercise.** The Discussion says that "even taking conservative estimates … practitioners can expect patients to experience clinically significant effects from walking, running, yoga, qigong, strength training, and mixed aerobic exercise". This no longer holds for mixed aerobic exercise when Look AHEAD is entered correctly.
* **SSRI.** The SSRI interval now crosses zero. This is a network effect through the shared control level and heterogeneity; no SSRI row was changed.

**Stays.** Every exercise arm still beats active controls. The authors already rated confidence in the evidence (CINeMA) as low for walking or jogging and very low for other treatments. Walking or jogging is still the strongest common modality, and the review's broad message that exercise helps depression is unaffected. The intensity, dose and moderator models were not refitted. `verify.py --write-corrected` writes a corrected data file so they can be (see [Reproduce](#reproduce)).

## Not verified

These rows are leads for follow-up and are not counted in the corrections above.

* **Low-SD rows whose source we could not read.** [`meta_arm_dispersion_scanner`](../../../python/tools/scanners/meta_arm_dispersion_scanner.py) flags baseline SDs that look like SEs in these studies:
  * Prakhinkit 2014
  * Maddux 2018
  * Mota-Pereira 2011
  * Balchin 2016
  * Cheng 2016
  * Jin 2019
  * Kuvačić 2018
  * Lanza 2018
  * Rashidi 2013
  * Beffert 1994
  * Cecchini-Estrada 2015
  * Setaro 1986
  * Sun 2022b

  Their full texts were not open. The stored g for Prakhinkit 2014 is −8.53.
* **Ravindran 2021 and Sun 2022b** also fail the stated formula. Their full texts were not open either.
* **Lavretsky 2022** fails the stated formula because the stored values divide by the SD of change reported in the paper. That is a recognised alternative, so it is not counted as an error here.
* **Irandoust 2019** is flagged but benign. The paper reports mean ± SD, and its inclusion window (BDI-II 14 to 19) explains the small SD.

## Notices and prior discussion

* **PubMed and Europe PMC** list one erratum ([bmj.q1024](https://doi.org/10.1136/bmj.q1024), 28 May 2024, a methods sentence about the standardising SD). They also list three comments: an editorial (q320) and letters on suicide (q609) and on primary care (q617). None concerns these rows.
* **Crossref** `updated-by` lists only the correction.
* **Retractions.** No retraction or expression of concern.
* **PubPeer** has no discussion. This was checked on 2026-12-18 with the repository's positive-control DOI.
* **Prior discussion.** In February and March 2024, a social media thread, quoted on the [s4me forum](https://s4me.info/threads/effect-of-exercise-for-depression-systematic-review-and-network-meta-analysis-of-randomised-controlled-trials-2024-noetel-et-al.37611/), pointed out that the −11.2 Look AHEAD effect is implausible. It did not identify the cause, the other trials or the effect on the pooled results.

## Reproduce

```bash
cd docs/audits/noetel-2024-bmj-exercise-depression
uv run --with numpy --with scipy --with pandas --with pyreadr python verify.py | tee verification_output.txt
uv run --with numpy --with scipy --with pandas --with pyreadr python verify.py --offline --write-corrected corrected.csv
```

The first command downloads the OSF file, checks its hash and checks 13 quotes against PubMed and PMC text. Its output is [`verification_output.txt`](verification_output.txt). The second writes the corrected rows so the authors' brms code, including the intensity and moderator models, can be rerun unchanged.

## Secondary leads and detector ideas

* **New detector.** [`meta_arm_dispersion_scanner`](../../../python/tools/scanners/meta_arm_dispersion_scanner.py) runs on any arm-level dataset (CSV, XLSX or RDS) and raises three kinds of flag:
  * SDs that look like SEs or CI half-widths, judged against the scale's median SD and sqrt(n), or by the coefficient of variation for rarely used scales.
  * Identical arm data under two study labels.
  * Stored effects that the stated formula does not reproduce, with the divisor they imply.

  On this dataset it flags all five verified trials and the 13 unverified leads above. Its one confirmed benign hit is a restricted-range inclusion window (Irandoust 2019).
* **Many meta-analyses share data on OSF, Zenodo or GitHub** as CSV or RDS files. Running the detector across those deposits would cover a whole class of quiet extraction errors, which no PDF or forest-plot scanner can see.
* **Hedges' correction at tiny n.** `esc::hedges_g(d, n)` uses 1 − 3/(4n − 9), which is 0 when n = 3 and 4 when n = 2. Five rows from arms of three people (Bonnet 2006, Brown 1992) are stored with g = 0, whatever the change. One row from a two-person arm (Brown 1992) is stored with g = +3.23. Any arm-based model that applies this correction to single arms should be screened for n ≤ 3.
* **Jing 2022 (Exercise + SSRI)** has a stored g of −8.0 and is the next most extreme value. It was not checked.
