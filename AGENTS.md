# AGENTS.md — Audit Science (`audit.science`)

Welcome to **Audit Science** (`https://audit.science`). This file defines the project's mission, editorial and scientific standards, architecture, operational workflows, and how to inspect live production status safely.

---

## 1. Mission & Product Intent

Audit Science is an automated, reproducible post-publication scientific forensics platform and public verification workbench.

**What we are optimizing for:**
- **Zero-false-positive credibility over raw volume.** Every public finding must be mathematically or visually reproducible from primary source files (PMC XML, publisher Source Data `.xlsx`/`.csv`, PDF vector objects, high-res figures, or genomic references like GENCODE).
- **Plain, factual, non-accusatory tone.** State exact numbers, formulas, PRNG seeds, or image overlaps plainly. **Never accuse authors of fraud, fabrication, or intent.** Let the verifiable evidence speak for itself, and always check for and link any published Correction, Erratum, Expression of Concern, or Retraction.
- **Readable for non-specialists AND verifiable for domain experts.** Every confirmed finding ships with:
  - Plain-English `lay_title`, `lay_summary`, `lay_what_happened`, `lay_why_it_matters`,
  - A structured `evidence_json.reader_brief` with a native visual (`StructuredVisual` table/bar/comparison) or clean unannotated side-by-side crops (`ImageComparator`),
  - A deterministic `verification_script` + `verification_output` so anyone can re-run the check.
- **Broad, generalizable detectors.** When a real-world case reveals a blind spot (e.g., unequal-length scaled columns, affine-transformed/appended PRNG streams, or publisher-hosted `.xlsx` files missing from NIHMS deposits), fix the **entire class of anomaly** across the literature rather than overfitting to one paper.
- **Maximize free public corpus coverage.** Audit across all `$0` public sources — PMC Open Access, NIH Author Manuscripts (`pmc-oa-opendata` S3), publisher-hosted open Source Data (`static-content.springer.com`, `cdn.elifesciences.org`, PLOS), and open data repositories (Dryad, Zenodo, Figshare, OSF, Dataverse) — prioritizing recent flagship papers (2024–2026) and `>10` citation papers first.

---

## 2. Quick Status & Prod DB Access

Local connection settings live in `.env.local` (gitignored — **never print or commit its contents**). All Python scripts load `DATABASE_URL` and optional GCP/GCS vars automatically via [`scripts/audit_db.py`](scripts/audit_db.py).

### Check live project status (start here!)
```bash
uv run scripts/project_status.py          # Human-readable live dashboard
uv run scripts/project_status.py --json   # Structured JSON
```
This prints:
- Confirmed findings by severity & `under_review` backlog
- Completeness gaps (`missing_reader_brief`, `missing_lay_copy`, `missing_impact_grade`, `missing_pubpeer_check`)
- Corpus coverage across `grade_s_candidates` (`scanned`, `pending`, `v5_done`, `v6_done`)
- Unreviewed `scanner_hits` queue (`status = 'new'`) ranked by Grade S / Grade A priority

### Run strict database invariant checks (mandatory after ANY DB write!)
```bash
uv run scripts/check_db_invariants.py --strict
```
Must return **0 errors** (and **0 warnings** except known pre-existing stale batch leases if any).

### Direct read-only SQL checks
Use `scripts/audit_db.py` (invoke with `uv run --with 'psycopg[binary]' python -c "..."`):
```python
import sys; sys.path.insert(0, "scripts")
from audit_db import connect
with connect() as conn:
    rows = conn.execute("SELECT COUNT(*) FROM findings WHERE effective_verdict = 'confirmed'").fetchall()
```

### Check live Cloud Run web service & batch scanner jobs
```bash
# Active Cloud Run web revisions & domain mappings
gcloud run services describe academicreview --region us-central1 --format="value(status.latestReadyRevisionName,status.url)"
gcloud beta run domain-mappings list --region us-central1

# Active / recent batch scanner executions
gcloud run jobs executions list --job science-audit-batch-scanner --region us-central1 --limit 10
```
*(Set `GCP_PROJECT` or configure default `gcloud config set project`.)*

---

## 3. Repository Architecture

| Path | Role |
|---|---|
| [`crates/api/`](crates/api/) | Rust `axum` + `sqlx` backend: `/rpc/*` JSON-RPC endpoints, SSR HTML + Open Graph tags + `window.__INITIAL_DATA__` hydration, pure-Rust `resvg` `1200×630` PNG OG card generator ([`og.rs`](crates/api/src/og.rs)), TTL RAM cache ([`cache.rs`](crates/api/src/cache.rs)), canonical-host 301 redirect middleware. |
| [`crates/scanners/`](crates/scanners/) | Rust Rayon-parallel deterministic forensic scanners (`pdf-vector`, `image-forensics`, `reagent-gencode`, `stats-closure`). |
| [`web/`](web/) | React 19 + Vite + Tailwind editorial frontend: headline findings feed, plain-English reader briefs, native [`StructuredVisual.tsx`](web/src/components/StructuredVisual.tsx), side-by-side [`ImageComparator.tsx`](web/src/components/ImageComparator.tsx), viewport-clamped glossary tooltips ([`AnnotatedText.tsx`](web/src/components/AnnotatedText.tsx)), and ForesightJS prefetching ([`ForesightLink.tsx`](web/src/components/ForesightLink.tsx)). |
| [`batch_scanner/`](batch_scanner/) | Cloud Run batch worker (`batch_v3`–`batch_v6`): PMC S3 + Europe PMC + publisher Source Data fetcher ([`fetch.py`](batch_scanner/fetch.py)), workbook/PRNG/midpoint/scaling forensics ([`source_data_forensics.py`](batch_scanner/detectors/source_data_forensics.py)), XML statistical/reagent forensics (`xml_forensics_v4.py`, `xml_forensics_v5.py`), image/blot/FACS forensics, and Cloud SQL lease worker ([`worker.py`](batch_scanner/worker.py)). |
| [`scripts/`](scripts/) | Corpus builders ([`build_grade_s_universe.py`](scripts/build_grade_s_universe.py), [`expand_public_corpus_w2.py`](scripts/expand_public_corpus_w2.py), [`expand_free_corpus_v3.py`](scripts/expand_free_corpus_v3.py)), status & invariants ([`project_status.py`](scripts/project_status.py), [`check_db_invariants.py`](scripts/check_db_invariants.py)), impact grading (`impact_grader_b2.py`), PubPeer novelty (`backfill_pubpeer_novelty.py`), and GCS proof upload (`upload_visual_proofs.py`). |
| [`infra/`](infra/) | Dockerfiles and Cloud Build deploy script ([`deploy_batch_scanner.sh`](infra/deploy_batch_scanner.sh)). |
| [`migrations/`](migrations/) | PostgreSQL 16 schema migrations. |
| [`docs/FRAUD_PLAYBOOK.md`](docs/FRAUD_PLAYBOOK.md) | Forensic methodology & triage playbook. |

---

## 4. Non-Negotiable Scientific & Engineering Rules

### A. Two-Stage Cross-Model Verification Pipeline
No scanner hit goes directly to the public site:
1. **Stage 1 — Primary Audit (Triage & Promotion):**
   - Independently download and inspect the primary source (PMC XML, publisher PDF, original `.xlsx`/`.csv`, high-res figure).
   - Reproduce the exact math or visual overlap with a self-contained deterministic script.
   - Check **PubMed, Europe PMC, and Crossref** for any linked Correction, Erratum, Expression of Concern, or Retraction.
   - If genuine, promote to `findings` with `effective_verdict = 'under_review'`, **0 review rows**, complete `lay_*` fields, and `evidence_json.reader_brief`.
   - If benign / false positive, mark the `scanner_hits` row `dismissed` with a concise verified reason (and note any scanner improvement opportunity).
2. **Stage 2 — Independent Cross-Model Adversarial Review:**
   - Must be performed by a **different model family** (e.g., Claude Opus reviewing Gemini promotions, or vice versa) that independently fetches the primary source and tries to disprove the finding (checking rounding, alternative tests, legitimate normalization, journal copyedits, published corrections).
   - Inserts a review row in `reviews`, sets `cross_model_verified = TRUE`, updates `effective_verdict` (`confirmed` or `dismissed`) and `effective_severity` (`critical`, `high`, `medium`, `low`, `inconsequential`).
3. **Stage 3 — Impact Grading & PubPeer Novelty:**
   - Every paper with confirmed findings must have `impact_grade` (`S`/`A`/`B`/`C`/`D`), `impact_score`, and `pubpeer_checked_at` / `is_on_pubpeer` populated (`scripts/impact_grader_b2.py`, `scripts/backfill_pubpeer_novelty.py`).
4. **Always Report Secondary Anomalies & Detector Feedback:**
   - In every primary-audit and adversarial-review wave summary, include a brief **"Secondary Leads & Detector Ideas"** note flagging (a) any *other* suspicious anomalies spotted in the audited papers/workbooks/figures that could inspire a new generalizable scanner, and (b) recurring false-positive patterns worth filtering out of existing detectors.

### A2. Severity & Outcome Impact Rubric (`conclusion_impact`)
- **`critical` (`crimson`):** Unmistakable undisclosed synthetic/PRNG data, systemic live `=RAND()`/`=RANDBETWEEN()` formulas supplying experimental panels or large data blocks, fabricated midpoints/scaled/shifted/spliced curves reaching published figures, or manipulated/cross-paper image duplications.
- **`high` (`amber`/`crimson`):** Major mathematical/statistical errors, retracted-source dependencies, multi-cell live `=RAND()`/`=RANDBETWEEN()` formulas materially distorting a group or figure, or unedited single-panel copy-paste slips reaching published figures.
- **`medium` (`amber`, excluded from public headline feed):** Isolated/localized 1–2 cell live `=RAND()`/`=RANDBETWEEN()` formulas that are skipped by downstream formulas or shift summary statistics by a negligible margin (e.g., 1 of 30–60 cells). Do not grade single-cell negligible `RAND()` formulas as `high`/`critical`.
- **Live `=RAND()` / `=RANDBETWEEN()` explainer spec:** Always represent confirmed live Excel volatile-formula findings with `kind: "volatile_formula"` (`build_volatile_formula_spec` in `scripts/explainer_spec_builder.py`), showing the literal formula bar, animated `Saved in file` vs `Recalc #1/#2/#3` draws, and the true affected/total ratio — never `averages/derived`.
- **`changes_or_invalidates_outcome` ("Changes outcome"):** Apply whenever:
  1. **Undisclosed synthetic/PRNG data, live `=RAND()` formulas, or fabricated/manipulated measurements supply core experimental data** behind a primary figure, key treatment comparison, or headline quantitative claim — because an outcome relying on data that is not what it was claimed to be is no longer established (even if another panel or partial subset still trends in the same direction).
  2. **Removing or correcting the affected data flips a headline statistical test or removes the primary empirical basis** for a reported result.
- **`undermines_key_figure`:** Reserve for cases confined to a **source-data-only table** where the published figure plots different numbers, a **single secondary/supporting panel** not carrying a headline claim, or an unedited slip leaving the core outcome intact.

### B. Image Proof Policy
- Always extract crops from the **original source PDF/figure** — **never add red boxes, arrows, text labels, or synthetic overlays** onto image comparator crops.
- Upload clean crops via `scripts/upload_visual_proofs.py` and verify HTTP 200, byte equality, and `Cache-Control: immutable`.

### B2. Canonical `evidence_json.reader_brief` & `StructuredVisual` Schema
Every confirmed finding's `evidence_json.reader_brief` MUST strictly match `ReaderBrief` (`web/src/readerBrief.ts`) and `StructuredVisualData` (`web/src/components/StructuredVisual.tsx`):
```json
{
  "study_type": "Short study domain label",
  "paper_overview": "2–3 plain-English sentences describing the paper, journal/year, and what the affected figure/table claims (REQUIRED for Section 1 · The study).",
  "what_we_found_title": "Concise factual headline for the anomaly",
  "what_we_found": "Plain-English explanation of the exact reproducible anomaly (NEVER use legacy key `what_happened`).",
  "scope_tone": "crimson | amber | teal | neutral",
  "scope_verdict": "One-sentence summary of what the anomaly affects.",
  "scope_explanation": "Plain-English explanation of what is affected and what remains intact (NEVER use legacy key `why_it_matters`).",
  "visual": {
    "kicker": "Source Data audit · Fig. X (MOESM#)",
    "title": "Descriptive title for the visual comparison",
    "subtitle": "Optional one-line subtitle",
    "stats": [
      { "label": "Metric", "value": "9 / 9", "tone": "crimson", "note": "Optional context" }
    ],
    "table": {
      "headers": ["Col 1", "Col 2", "Col 3"],
      "align": ["left", "right", "right"],
      "rows": [
        ["Row A", { "text": "1.2345", "mono": true }, { "text": "Exact match", "tone": "crimson" }]
      ]
    },
    "caption": "Short factual source caption"
  }
}
```
- **FORBIDDEN shapes (render blank or broken boxes on the site):**
  - Never emit flat `visual: { "type": "table", "columns": [...], "rows": [...] }` — tabular data MUST live under `visual.table: { headers, align?, rows }`.
  - Never emit top-level `table_headers`, `table_rows`, `visual_type`, or `visual_title` outside `visual`.
  - Never omit `paper_overview`, and never use legacy `what_happened` / `why_it_matters` in place of `what_we_found` / `scope_explanation`.
  - Visual-forensics findings with GCS side-by-side image crops (`image_pairs` / `visual_proofs`) may omit `visual` (rendered via `ImageComparator`), or include a canonical `visual` summary alongside the crops.

### C. Database & Concurrency Discipline
- Wrap all multi-table promotions/reviews/backfills in **one atomic transaction** taking `SELECT pg_advisory_xact_lock(99001)` before allocating IDs (`MAX(id) + 1`).
- Always preserve existing `evidence_json` keys when adding/updating `reader_brief` (`evidence_json || jsonb_build_object(...)`).
- Never leave `findings` in `confirmed` state without `cross_model_verified = TRUE`, `reader_brief`, and refreshed `lay_*` copy.
- Always perform an exact post-commit readback on a fresh connection and run `uv run scripts/check_db_invariants.py --strict`.

### D. Open-Source & Security Hygiene
- **Never commit or print secrets, `.env.local`, database passwords, or personal local paths (`/home/...`).**
- Parameterize GCP project IDs, GCS bucket names, and canonical domains via env vars (`GCP_PROJECT`, `GCS_CORPUS_BUCKET`, `GCS_PUBLIC_BUCKET`, `PUBLIC_BASE_URL`, `REDIRECT_HOSTS`).
- Keep `data_tmp/`, `corpus_local/`, `target/`, and `web/dist/` out of git.

---

## 5. Testing & Deployment Commands

### Run tests
```bash
# Rust workspace (API + core + scanners)
cargo test --workspace

# Python, all of it (about 5 CPU minutes, 2 on the clock at -n 8). The batch worker uses a patched scanner binary.
stage=$(mktemp -d)
bash infra/stage_batch_scanner.sh "$stage"
cargo build --manifest-path "$stage/Cargo.toml"
PATH="$stage/target/debug:$PATH" uv run --python 3.12 --with-requirements requirements-dev.txt pytest -q -n 8

# Frontend typecheck + build
(cd web && pnpm build && node --test tests/*.test.mjs)
```
Tests cannot reach the live database: `conftest.py` blocks `DATABASE_URL`. A test that needs SQL takes the `scratch_db` fixture, a throwaway local Postgres with the migrations applied (skipped if `initdb` is missing).

Tests that check a detector against a real paper are marked `@pytest.mark.corpus("data/...")` and skip when the file is absent. Run them before changing those detectors: `GCS_CORPUS_BUCKET=<bucket> bash scripts/fetch_test_corpus.sh` (about 750 MB). Keep these files out of git.

*(Tip: if `/tmp` is tight on disk space, export `TMPDIR` and `CARGO_TARGET_DIR` to a scratch directory with free space.)*

### Release the web app (audit.science)

Push the tested, merged commit to `main` once. The native GitHub Cloud Build trigger `audit-science-web` runs automatically on web, API, core, Cargo, Docker and web release pipeline changes. Scanner-only and documentation-only commits outside these paths skip the web release. Batch jobs have their own deployment below.

```bash
git fetch origin main
# Merge origin/main, resolve conflicts and run the tests above before pushing.
git push origin HEAD:main
# Find the build for the pushed commit, follow it, then check the public site.
gcloud builds list --region=global --filter="substitutions.COMMIT_SHA=$(git rev-parse HEAD)" --format='table(id,status,createTime)'
gcloud builds describe BUILD_ID --region=global --format="value(status,logUrl)"
gcloud run services describe academicreview --region=us-central1 --format="json(status.traffic)"
```

Wait for the build and traffic switch, then verify the changed behavior on the public domain. If a newer web push supersedes yours, check that it contains your commit and follow the newer build. For a deliberate retry of the current remote main only, run `bash infra/deploy_web.sh`. Never run it after a normal push or deploy a local checkout directly.

[Cloud Build](infra/cloudbuild-web.yaml) runs [the build](infra/build_web.sh) and [stages the immutable image](infra/promote_web.py) without traffic. It checks the homepage, favicon, totals and ranked findings, verifies the newest web build and revision, then sends traffic to that specific revision. A failed check keeps the previous revision serving. The release account can update this service and use its dedicated runtime identity. Keep the default Compute Engine account out of this path.

The eight-core Docker builder reuses the API runtime and frontend dependencies by input hash, with a weekly refresh. Update the hash inputs and trigger file filters when adding build inputs. The global trigger provides `_TRIGGER_ID` equal to its own ID. Cloud Run and Artifact Registry are in `us-central1`. Run `python3 -m unittest discover -s infra -p 'test_*web.py'` for release checks.

### Deploy & run `batch_v6` scanner job on Cloud Run
```bash
# Build & update Cloud Run job image
bash infra/deploy_batch_scanner.sh

# Scan pending papers (ordered by priority_score DESC, citations DESC)
gcloud run jobs execute science-audit-batch-scanner --region us-central1 \
  --tasks 30 --update-env-vars BATCH_SCAN_MODE=normal,BATCH_CORPUS_FILTER=all,BATCH_MAX_PAPERS=1000 --async

# Rescan already-scanned papers with new v6 detectors (affine PRNG, unequal-length scaling, publisher Source Data)
gcloud run jobs execute science-audit-batch-scanner --region us-central1 \
  --tasks 55 --update-env-vars BATCH_SCAN_MODE=v6_rescan,BATCH_CORPUS_FILTER=S_only,BATCH_MAX_PAPERS=1000 --async
```

### Expand free public corpus (`>10` citations + recent flagships)
```bash
uv run scripts/expand_free_corpus_v3.py --min-citations 10 --recent-year 2024 --limit 100000 --apply
```
