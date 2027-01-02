# External findings

This folder holds findings submitted from outside the automated pipeline, in the same
shape the Stage-1 promotion gate expects. Each finding is a self-contained folder:

```
external_findings/<PAPER_ID>/
  finding.json           # finding record + evidence_json.reader_brief (see below)
  verify.py              # standalone deterministic reproduction from primary files
  verification_output.txt # output of verify.py on the published file
  README.md              # one-screen summary, source URL and SHA-256
```

The record mirrors the fields the internal gate validates
(`scripts/audit_queue_cli.py`: `PROMOTE_REQUIRED_FIELDS`, `READER_BRIEF_REQUIRED_FIELDS`,
`VALID_ISSUE_TYPES`, `VALID_IMPACTS`, `VALID_SEVERITIES`) and the `ReaderBrief` shape in
`web/src/readerBrief.ts`:

- required top-level strings: `paper_id`, `title`, `summary`, `lay_title`, `lay_summary`,
  `lay_what_happened`, `lay_why_it_matters`, `category_canonical`, `issue_type`,
  `initial_severity`, `conclusion_impact`, `verification_script`, `verification_output`,
  `rationale`
- `evidence_json.reader_brief` must include `paper_overview`, `what_we_found`,
  `scope_verdict`, `scope_explanation`; tabular visuals belong under
  `reader_brief.visual.table` (`headers`, `align`, `rows`)
- external submissions have not been through Stage-1/Stage-2 review, so they are
  candidates: the maintainers still run the two-stage verification (independent
  primary-source reproduction + a different-model-family adversarial review), the
  PubPeer gate and the four-source notice check before anything is public.

Submitted:

- `PMC13323733/` — 99% pairwise comparison CI bound columns in the real-data Source Data
  equal the 95% bounds (doi:10.1038/s41467-026-72185-2).
