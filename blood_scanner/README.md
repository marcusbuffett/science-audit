# `blood_scanner` — Zero-Python Forensic Compute Engine & Cross-Paper Index

Complete Blood (`0.0.26`) compute engine replacing the Python `batch_scanner/` and `python/` detector/indexing suites, paired with the audited Rust queue/TLS/PostgreSQL worker shell in [crates/batch-worker/](../crates/batch-worker/).

## Safety Boundary

Blood is pre-alpha and its cryptography and TLS are unaudited. `blood_scanner` performs **zero** network I/O, TLS, auth, or cryptographic verification — it operates strictly on local files and in-memory buffers. All PostgreSQL leases, HTTPS fetches, and archive staging live in [crates/batch-worker/](../crates/batch-worker/) using audited Rust (`sqlx` + `reqwest`/`rustls`).

## Architecture (18 Blood Modules, ~13.6k LOC, 3.8 MB Release Binary)

| Module | Responsibility |
|---|---|
| `src/types.blood` | Shared `@derive(std.Json)` schemas and `@derive(Copy, std.SoA)` columnar tables |
| `src/simd_kernels.blood` | `std.simd.i8x32.sdot` (512-D/216-D/64-D SQ8 cosine), `f32x8.fma` ZNCC, `f64x4.fma`, popcount/Hamming |
| `src/sscd_resnet50.blood` | Pure-Blood SSCD-ResNet50 (`sscd_disc_mixup_fp32_v1`): direct `.onnx` Protobuf loader + zero-trap/zero-spill NHWC 512-bit AVX-512 VNNI (`u8x64.usdot`) `4×64` kernel (FP32 stem + first 2 stem-consuming convs + GeM(`p=3`) + 512-D linear + L2-norm; `0.999419` mean cosine, `89.86%` vs `89.90%` aggregate R@1 across 6,990 queries; **265.75 panels/s @ 8T — 2.13× faster than ONNX Runtime FP32**) |
| `src/visual.blood` | Pure-Blood image decoding (`pkg/image`), recursive gutter panel segmentation, `phash64`/`dhash64`, 216-D blot `|DCT|` SQ8, 512-D `MultiScaleDctColor` SQ8, within-paper forensics (`blot_speckle`, `panel_reuse`, `fluorescence`, `peripheral_peaks`, `vertical_splice`), in-memory SIMD matching |
| `src/visual_deep.blood` | Pure-Blood multi-scale DoG keypoints + SIMD descriptors + RANSAC homography, overlay masking, DAPI channel mismatch, single-band blot reuse, small-patch clone, stain LUT invariance, partial tampering, eraser-box mask, FACS constellation |
| `src/panel_db.blood` | Persistent zstd-compressed cross-paper image DB (`.bpdb`), 4×16-bit multi-index pHash/dHash LSH, parallel SIMD `i8x32.sdot` sweep/query, hub-degree quarantine, DOI/title/correction FP gate, author-overlap stratification |
| `src/workbook.blood` | Single-pass `.xlsx`/`.xlsm` (`pkg/zip` + `pkg/xml`) & `.csv`/`.tsv` parser + volatile `=RAND()`/`=RANDBETWEEN()`, midpoint, duplicate column, partial/cross-sheet scale/shift/affine, formula override, replicate formula, MT19937 PRNG |
| `src/workbook_ext.blood` | Extended v8–v19 workbook forensics (`offset_clone_splice`, duplicate replicate blocks, fractional-tail clones, row-permutation clones, precision cliffs, PCG64 PRNG) + OOXML hidden sheets/container history |
| `src/fcs_raw.blood` | Binary FCS 2.0/3.0/3.1 flow cytometry parser + duplicate/cross-file/periodic event detectors |
| `src/numeric_index.blood` | "Shazam for Source Data": Stage-1 FP guards, curvature-anchored affine & `d2` angle shingles, winnowed 4-sig-fig 6-grams, 16-perm MinHash LSH, 64-D SQ8 curve vectors, fractional-tail/`dx` shingles, OOXML genealogy |
| `src/numeric_db.blood` | Persistent zstd-compressed Shazam numeric DB (`.bndb`) + cross-paper SIMD/shingle sweep + OOXML genealogy UID collision detector |
| `src/xml_stats.blood` | Streaming JATS XML parser (`pkg/xml`) + pure-Blood Student-$t$/$F$ p-values (regularized incomplete beta), Wald/Wilson/Clopper-Pearson CIs, 17 v3/v4/v5/v7 statistical closure rules |
| `src/pdf_vector.blood` | Pure-Blood `pkg/pdf` vector plot trace/dot-cloud duplication, Kaplan-Meier step-lattice & HR closure, embedded JPEG extraction |
| `src/reagent_bio.blood` | Primer/oligo/siRNA/shRNA sequence extraction & GENCODE FASTA target verification |
| `src/domain_forensics.blood` | Carlisle-Stouffer & Bolland RCT balance, tortured phrases, DEG/qPCR/GWAS/HWE closure, spectroscopy duplication/splice, microdata duplicate rows, code forensics |
| `src/review.blood` | JATS figure caption extraction, `ZERO_TP_RULES`/`HIGH_FP_RULES` filters, lead grouping & 256-cap |
| `src/worker_model.blood` | Exhaustive `verify.spec` formal proof of the distributed worker claim/lease/requeue/timestamp-fence/deferred-commit protocol (6,459 states proved; unfenced bug refuted in 7 steps) and rounding-interval soundness (10,202 states proved) |
| `src/main.blood` | Multi-core CLI (`std.tasks.PoolTasks` + `std.tasks.par_map`) |

## Build & Run (Zero Python)

```bash
export PATH="$HOME/.blood/bin:$PATH"
(cd blood_scanner && BLOOD_CPU=native blood check && BLOOD_CPU=native blood test && BLOOD_CPU=native blood build --release -o blood_scanner)
cargo build --release -p science-audit-batch-worker

# Offline smoke check (7 XML rules + 6,459-state formal proof, zero Python)
./target/release/science-audit-batch-worker smoke --blood-bin ./blood_scanner/blood_scanner

# Scan a paper or corpus
BLOOD_THREADS=8 ./blood_scanner/blood_scanner scan-corpus /path/to/papers --mode all

# Persistent cross-paper image database (.bpdb)
BLOOD_THREADS=8 ./blood_scanner/blood_scanner build-panel-db /path/to/papers --out panels.bpdb
BLOOD_THREADS=8 ./blood_scanner/blood_scanner sweep-panel-db panels.bpdb --min-cos-visual 0.85 --min-cos-blot 0.85
BLOOD_THREADS=8 ./blood_scanner/blood_scanner query-panel-db panels.bpdb /path/to/one_paper

# Persistent cross-paper Shazam numeric database (.bndb)
BLOOD_THREADS=8 ./blood_scanner/blood_scanner build-numeric-db /path/to/papers --out numeric.bndb
BLOOD_THREADS=8 ./blood_scanner/blood_scanner sweep-numeric-db numeric.bndb
```

## Measured Benchmarks (AMD EPYC 9645, Blood `0.0.26`)

| Workload | Python Reference | Rust Reference | Blood (`blood_scanner`) |
|---|---:|---:|---:|
| JATS XML closure (23 real XMLs, 2.35 MB) | 1.741s (1T) | 0.235s (1T) / 0.109s (8T) | **0.039s (1T, 9.5 MB RSS)** |
| 10 real `.xlsx` workbooks (4.48 MB, full v3–v19 + container + domain + Shazam) | 55.56s + 6.56s (266 MB RSS) | — | **0.24s** scan + **0.05s** index (8T) — **>200× faster** |
| 30 real `.xlsx` workbooks (91.6 MB, 74 sheets, 13,797 cols) | 88.32s (forensics only) | — | **1.47s** total (8T: 0.98s scan + 0.38s index) |
| 39 real PDFs (vector plots + KM + embedded JPEGs) | — | 0.927s (8T) | **0.367s (8T, 106 PDFs/s)** — **2.5× faster than Rust** |
| SSCD-ResNet50 inference (1,165 real scientific panels, 8T) | 124.67 panels/s (ONNX Runtime FP32, preprocessed) | — | **265.75 panels/s (4.38s, incl. preprocess)** — **2.13× faster than ONNX Runtime** (`0.999419` mean cosine) |
| Persistent `.bpdb` image DB with SSCD-ResNet50 (20 papers, 1,165 panels) | — | — | **6.73s (8T) / 5.99s (16T)** end-to-end build, **10.0 ms** full SIMD sweep, **2.4 ms** query |
| Full 17-module scan (20 papers, 145 figs, 39 PDFs, 2 books, 23 XMLs) | >180s | 2.67s (8T, no books/deep visual/domain) | **3.15s (8T, all 17 modules)** |
| Release binary size | — | 9.4 MB (`scanners`) | **3.8 MB** (`blood_scanner`) |
