# External finding: PMC13323733 — 99% pairwise comparison CI bounds duplicate the 95% bounds

- **Paper:** *Integrating common and rare variants improves polygenic risk prediction across diverse populations* — Nature Communications 2026, doi:10.1038/s41467-026-72185-2 (PMC13323733, PMID 42031785)
- **Source examined:** Source Data `41467_2026_72185_MOESM6_ESM.xlsx` (SHA-256 `ae40f0ea6fc4a6d33314327cee0dcacd2a4b49a01dadfbf631b2be68ba008076`), from `pmc-oa-opendata.s3.amazonaws.com/PMC13323733.1/`
- **Claim:** every 99% bootstrap CI bound reported for a pairwise R² or AUC comparison in the real-data sheets (Figures 4, 7; Supplementary Figures 7, 12, 19) is byte-identical to the matching 95% bound: **120 / 120 bound columns, 2,976 / 2,976 values**. In the same workbook the simulation comparison blocks (Figure 3; Supplementary Figure 1) have properly wider 99% bounds (36 / 36 distinct), and all 108 individual-estimate bound columns differ between 95% and 99%.
- **Reproduce:** `python verify.py` (downloads the workbook if not supplied; needs `openpyxl`). Output in `verification_output.txt`.
- **Schema:** `finding.json` follows the reader_brief fields required by `scripts/audit_queue_cli.py` (`PROMOTE_REQUIRED_FIELDS`, `READER_BRIEF_REQUIRED_FIELDS`) and the `ReaderBrief` shape in `web/src/readerBrief.ts`.
- **Checks:** Crossref / Europe PMC show no correction, EoC or retraction as of 2026-12-31; PubPeer has no comments on the article DOI or preprint DOI (positive control returns 17).
