# Cloud Run paper scanner

The worker claims up to ten pending rows at a time with PostgreSQL row locks. It
releases the connection during download and scoring. Each result transaction
checks the original claim timestamp, updates the queue, and writes review leads
under advisory lock 99001. The task with index zero requeues claims older than
65 minutes at startup, assuming the configured 60-minute task timeout.
Use a unique job ID per execution or let Cloud Run supply it. A platform retry
gets a fresh per-task budget. Inspect queue counts even after a successful job,
since individual paper failures are recorded and processing continues.

From the repository root, build and update the existing job using the configured
GCP account. Deployment changes only the image. Cloud Build runs an offline scan
with a temporary reference before publishing. Execution is a separate operation.

```bash
export GCP_PROJECT=<your-gcp-project>
export GCS_CORPUS_BUCKET=<your-corpus-bucket>
bash infra/deploy_batch_scanner.sh
gcloud run jobs execute science-audit-batch-scanner --project "$GCP_PROJECT" --region us-central1 --tasks 10 --update-env-vars BATCH_MAX_PAPERS=50 --wait
```

For a larger run, 50 tasks with a budget of 1,000 each can claim up to 50,000
pending papers. Actual parallelism depends on Cloud Run regional quota. Select
`BATCH_CORPUS_FILTER=all` to include A-grade candidates, `S_only` for S grades,
or `nih_author_manuscript` for the manuscript subset across grades.

```bash
gcloud run jobs execute science-audit-batch-scanner --project "$GCP_PROJECT" --region us-central1 --tasks 50 --update-env-vars BATCH_MAX_PAPERS=1000,BATCH_CORPUS_FILTER=S_only --wait
```

Use a Python 3.12 environment with the packages in `../requirements-dev.txt`.
The binary test uses a temporary reference. The SQL tests start a throwaway local
Postgres, so they need `initdb`, and never use the configured database.

```bash
stage=$(mktemp -d)
bash infra/stage_batch_scanner.sh "$stage"
cargo build --manifest-path "$stage/Cargo.toml"
cargo test --manifest-path "$stage/Cargo.toml"
export PATH="$stage/target/debug:$PATH" PYTHONPATH=.:python OPENBLAS_NUM_THREADS=1
python -m batch_scanner.smoke
python -m pytest -q -n 8 batch_scanner/tests
```

Use the staged binary for batch tests. The staging script applies
`infra/batch_scanner.patch` to a private copy of the shared scanner crate. It
adds signed interval parsing and tracks page-local paint operations for each
dot cloud and trace. Changes to the shared crate may require refreshing the patch.

## Batch v3

By default all engines run. Set `BATCH_FAST_CLINICAL_ONLY=1` for XML-only
clinical, stats and oligo checks. The worker fetches the candidate's XML
directly from S3 or uses Europe PMC full text. It skips package, PDF, workbook
and image downloads. It uses the same queue and completion states, so a clean
result in this mode covers only those XML checks. Runtime depends on asset
availability, database concurrency and GENCODE work.

* `accuracy_outside_sens_spec` records all three rates as percentages and the
  distance outside the sensitivity–specificity range in percentage points.
  A gap of exactly 0.5 points is allowed.
* `diagnostic_ci_full_n` replaces the single-row full-cohort rules. At least
  two distinct rows in one table must match both bounds of a full-N 95% Wald,
  Wilson or Clopper–Pearson interval within 0.25 points. N must be at least 30.
  The subgroup must be at most 60% of N and its interval at least one point wider.
  Intervals are stored as proportions. The ratio is subgroup width divided by
  published width. Review inferred counts, rounding and the published method.
  Clopper–Pearson uses the nearest whole success count. Wald includes the
  continuity-corrected variant (`wald_cc`). For transposed tables, cohort
  totals can come from the immediately preceding table when all arm names
  match and each size is unambiguous.

The private Rust patch also confines oligo control labels to the same row
or attached prose, canonicalizes Hrs to HGS, and filters duplicate article
PDF pairs, small drawings and regular grids. Midpoints exclude summary and
interval headers and consistently ordered unlabeled bounds.

Results use the `batch_v3/` prefix. Exact midpoint, raw replicate formula,
seeded stream, duplicate column and duplicate replicate row leads rank at 0.97. Other rules default to
0.95. Across sheets, an identical metric or summary reference needs matching
IDs on at least 70% of observations to suppress a duplicate.

The image checks exclude text-like panels and same-figure fluorescence or grayscale views with
a shared channel at near-identity alignment. Blot clones need a flanking grain
correlation of at least 0.68, a patch of at least 24 by 16 pixels, and a combined
score more than 0.25 above the best other lane. A strip without a usable control cannot establish that margin.
Independent PDF drawings can legitimately repeat, for example when two plots
show the same trial control arm. Check the study design before promotion.

## Batch v7

`xml_forensics_v7.py` closes diagnostic-accuracy and baseline tables (results
use the `batch_v7/` prefix; one hit per table, failing rows aggregated, worst first):

* `youden_mismatch`: J outside Sens + Spec − 1 by more than 0.025 after rounding
  (J on either scale; |J| accepted for an inverted test direction).
* `lr_inconsistent`: LR+ vs Sens/(1−Spec) (Spec < 0.99) and LR− vs (1−Sens)/Spec
  (Sens < 0.99), at least 20% relative and 0.15 absolute beyond the rounding interval.
* `tp_fp_tn_fn_rate_mismatch`: printed rates at least 2 points from the printed 2×2
  counts (continuity-corrected rates accepted). Silent when a consistent column
  permutation or PPV/NPV or Sens/Spec header swap explains every row of a section.
* `fraction_pct_mismatch`: `k/n (p%)` cells at least 1.5 points off, and diagnostic
  percentages above 100.5%.
* `pooled_outside_subgroups`: a Total mean outside both subgroup means by more than
  0.5 + 0.02·|ΔM|, or a Total SD more than 20% below both subgroup SDs.

Skipped: pooled or meta-analytic summary tables (LR and J), mean (SD) metrics
averaged across folds, p-value, CI, I², mean and threshold rows or columns, weighted
or row-percentage tables, category ratios (`high / low`), SE/SEM tables (SD check),
and cells that stack several values.

Workbooks add `workbook_formula_override`, an isolated literal inside a run of at
least six cells sharing one relative formula, outside its neighbours' range with
inputs present. It also adds `cross_sheet_column_scale`, a column repeated in
another sheet at one constant non-unit factor (n ≥ 20, relative error ≤ 1e-4).
Candidates are bucketed by the rank order of their first eight values. Factors
that match a column mean or median, or differ between columns of the same sheet
pair, indicate normalisation and are skipped. v6.2 makes the `exact_midpoint`
tolerance scale-relative and skips partial scale, shift and affine pairs linked
by, or rescaled through, live formulas. Rescan with `BATCH_SCAN_MODE=v7_rescan`.

## Interpretation and limits

* A hit is a lead for review. The score is a ranking weight, not a calibrated
  probability. Review captions, panel assignments, source labels, normalization,
  study design, and confidence interval methods before drawing conclusions.
* Clean means no high-tier matches on available inputs. Some NIH manuscripts
  contain only XML. Logs include counts for PDFs, XML, raster files, and books.
  Image engines operate on standalone rasters. PDF analysis uses vector objects
  and text tables. There is no OCR.
* Workbooks are checked by column and across numbered replicate rows with distinct gene labels. Seed checks cover the first eight
  unscaled, unrounded draws. Clinical checks require explicit headers and
  sufficient denominators. The corpus image scanners contribute their existing
  panel segmentation and geometric checks.
* Inputs are staged on Cloud Run's memory-backed filesystem. The worker removes
  them after each paper, including exceptions. Guardrails include 512 MiB of
  staged package data including archive expansion, 256 MiB of expanded XML per
  workbook, 15 million populated cells per sheet, and 320 megapixels of rasters total.
  A limit or decoding exception can produce a failed row. No partial results
  are saved as clean.

Promotion requires a matching JATS figure caption for microscopy, blot,
cytometry, and colony or specimen matches. This can miss uncatalogued or
supplementary images. The PDF filter drops small, repetitive, or loosely
matching vectors and uncorroborated shared resources. The worker groups
related matches into one lead per rule per paper, with up to five examples.
These filters were tightened against the smoke sample. Its retained lead
count is not an independent estimate of precision.
