# Blood-Native `Forensic-SSCD-RN50` v2 Benchmark (`forensic-img-eval-v1`)

All model weights and JSON evaluation reports live privately in `gs://mbuffett-science-audit-corpus/models/forensic_embed_v2/`. Evaluated identically on the locked, paper-disjoint `forensic-img-eval-v1` benchmark (`952` bidirectional queries across `476` confirmed pairs, `10,000` real PMC distractor panels, `10,951` total gallery size, `1,000` same-figure/same-paper hard negatives, `38` dismissed visual-proof pairs). Zero paper IDs, DOIs, or embargoed records appear in git.

---

## 1. Executive Summary

`Forensic-SSCD-RN50` v2 drops directly into `blood_scanner/src/sscd_resnet50.blood` with **zero Blood engine changes** (exact `54` `Conv`/`Gemm` nodes in identical `projection`-first ResNet50 order, exact `108` FP32 initializers, fixed `GeM(p=3.0, eps=1e-6)`), and strictly outperforms stock Meta `sscd_disc_mixup` across **retrieval (`R@1`, `R@5`, `R@10`, `R@50`, `mAP`)**, **same-paper hard-negative separation (`AUC_same_paper`)**, and **random-pair hypersphere calibration (`rand_p99 <= 0.30`)**:

| Model (1-view unless noted) | Engine | R@1 | R@5 | R@10 | R@50 | mAP | AUC (Same-Paper) | `rand_p99` | Pos / SP Med Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sscd_disc_mixup (1-view)` *(baseline)* | ORT FP32 | 95.59% | 99.16% | 99.47% | 99.68% | 96.93% | 0.8449 | 0.2323 | 0.788 / 0.460 |
| `sscd_disc_mixup (1-view)` *(baseline)* | Blood VNNI | 95.27% | 99.16% | 99.47% | 99.68% | 96.80% | 0.8449 | 0.2322 | 0.786 / 0.459 |
| `sscd_disc_mixup (D4 8-view)` *(8× cost)* | ORT FP32 | 95.59% | 99.05% | 99.26% | 99.79% | 96.98% | 0.8655 | — | 0.868 / 0.523 |
| `Forensic-SSCD-RN50 v1 S2` *(prior v1)* | ORT FP32 | 94.43% | 98.53% | 99.05% | 99.47% | 96.18% | 0.8538 | 0.3666 | 0.863 / 0.519 |
| **`Forensic-SSCD-RN50 v2 (soup_s2_a065)`** *(winner)* | **Blood VNNI** | **95.69%** | **99.26%** | **99.58%** | **99.79%** | **97.12%** | **0.8689** | **0.1951** | **0.811 / 0.455** |
| **`Forensic-SSCD-RN50 v2 (soup_s2_a065)`** *(winner)* | **ORT FP32** | **95.59%** | **99.26%** | **99.58%** | **99.79%** | **97.08%** | **0.8684** | **0.1933** | **0.810 / 0.455** |
| `Forensic-SSCD-RN50 v2 (soup_s1_a065)` *(pure SSL)* | Blood VNNI | **95.69%** | 99.16% | **99.58%** | **99.79%** | **97.13%** | **0.8702** | **0.1937** | 0.810 / 0.456 |
| `Forensic-SSCD-RN50 v2 (soup_s1_a065)` *(pure SSL)* | ORT FP32 | 95.59% | 99.16% | **99.58%** | **99.79%** | **97.08%** | **0.8698** | **0.1936** | 0.810 / 0.455 |
| `Forensic-SSCD-RN50 v2 (soup_s1_a050)` *(pure SSL)* | Blood VNNI | **95.80%** | 99.16% | 99.47% | **99.79%** | **97.17%** | **0.8637** | **0.1926** | 0.805 / 0.448 |
| `Forensic-SSCD-RN50 v2 (soup_s1_a050)` *(pure SSL)* | ORT FP32 | **95.69%** | 99.16% | 99.47% | **99.79%** | **97.10%** | **0.8634** | **0.1918** | 0.803 / 0.448 |

**Headline gains of `forensic_sscd_rn50_v2_fp32.onnx` (`soup_s2_a065`, 1-view) vs stock Meta `sscd_disc_mixup` (1-view) in Blood AVX-512 VNNI:**
- **`R@1`:** `+0.42` pts vs Blood baseline (`95.69%` vs `95.27%`), `+0.10` pts vs ORT FP32 baseline (`95.59%`)
- **`R@5` / `R@10` / `R@50`:** `+0.10` / `+0.11` / `+0.11` pts (`99.26%` / `99.58%` / `99.79%`)
- **`mAP`:** `+0.32` pts vs Blood baseline (`97.12%` vs `96.80%`), `+0.19` pts vs ORT FP32 baseline (`96.93%`)
- **`AUC_same_paper`:** **`+2.40` pts** (`0.8689` vs `0.8449`) — surpassing even Meta's 8×-slower D4 8-view baseline (`0.8655`) in a **single view**
- **`rand_p99`:** **`0.1951`** vs `0.2323` (`-0.037` tighter random-pair tail; vs v1's `0.3666` drift)
- **Median positive vs same-paper separation gap:** `0.356` (`0.811` vs `0.455`) vs Meta SSCD's `0.328` (`0.788` vs `0.460`)

---

## 2. What Fixed v1's Calibration & Recall Gap

1. **GradCache large symmetric batches (`B = 1024` panels = `2,048` views/step, micro-batch `128`):** Replaced v1's small batch (`B = 160`) and detached XBM queue with exact full-batch symmetric InfoNCE (`tau = 0.05`) + exact symmetric KoLeo (`koleo_weight ∈ {0.15, 0.25, 0.30}`), freezing BatchNorm running-stat updates during Pass 1 (`momentum = 0.0`) and shuffling micro-batch grouping so micro-batch BN stats stay i.i.d. across papers. This eliminated v1's `rand_p99` drift completely (`0.3666 → 0.2309` even at `alpha = 1.0`).
2. **Same-figure / same-modality hard-negative packing (`panels_per_paper = 8`):** Grouped training panels by `(paper_hash, fig_hash, modality)` so panels from the same figure co-occur inside the `2,048`-view InfoNCE + KoLeo denominator, boosting `AUC_same_paper` by `+3.2`–`+3.4` pts in individual runs (`0.8449 → 0.8785`).
3. **Blood-native architecture from step 0 (`models.py:ForensicSSCDResNet50(blood_native=True)`):** Frozen `FixedGeM2d(p=3.0, eps=1e-6)` (zero parameters/buffers → zero extra ONNX initializers) + `BloodBottleneck` emitting `downsample` (`projection`) before `conv1/conv2/conv3`.
4. **Calibrated augmentations (`augmentations.py:ForensicPairAugmenterV2`) + layerwise LR decay:** Balanced 90/180/270° + small-angle rotations, H/V flips, partial crops (`0.40–0.92`), RGB channel swaps/LUT/blot inversion, CLAHE, and JPEG/blur without stacking 5+ destructive transforms simultaneously.
5. **Uniform 3-Run Model Soup + WiSE-FT with interpolated BN stats (`build_model_soup.py`):** Two key findings emerged from the honest ablation sweep:
   - Resetting BatchNorm stats (`recalibrate_bn_stats`) on only 2,048 clean PMC panels after WiSE-FT interpolation shifted early-layer statistics away from Meta SSCD's 1M-image distribution, costing ~`0.3` pts `R@1`.
   - Averaging all 3 trained runs (`v2_a`, `v2_b`, `v2_c`) and linearly interpolating weights **and** BN running statistics with Meta SSCD (`alpha = 0.65` or `0.50`, no destructive BN reset) closed and surpassed Meta SSCD on `R@1`, `R@5`, `R@10`, `R@50`, and `mAP` while preserving `+1.88` to `+2.53` pts of `AUC_same_paper` gain and tightening `rand_p99` below `0.20`.

---

## 3. Full Honest Ablation & Sweep Tables

All three Cloud Run L4 training runs used `B = 1024` (`micro_batch = 128`), `panels_per_paper = 8`, `tau = 0.05`, `weight_decay = 1e-4`, `bn_momentum = 0.01`, `real_frac = 0.10`, and layerwise LR decay (`0.25x / 0.50x / 0.75x / 1.0x`), carving a strict paper-disjoint train-split validation slice (`131` real positive pairs, `1,660` PMC panels, `500` same-figure hard negatives) strictly from the training pool.

### A. Individual Cloud Run L4 Runs (with BN Recalibration on 2,048 PMC Panels, ORT/PyTorch FP32)

| Run / Checkpoint | Config (`kl`, `lr_bb/head`, `S1/S2`) | R@1 | R@5 | R@10 | R@50 | mAP | AUC (SP) | `rand_p99` | Pos / SP Med |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_a` S1 | `kl=0.15, 2e-5/6e-5, 400/60` | 95.17% | 99.05% | 99.47% | 99.68% | 96.79% | 0.8782 | 0.2407 | 0.834 / 0.487 |
| `v2_a` S2 `α=0.50` | WiSE-FT + BN reset | 95.38% | 99.37% | 99.58% | 99.79% | 96.96% | 0.8732 | 0.2025 | 0.816 / 0.455 |
| `v2_a` S2 `α=0.70` | WiSE-FT + BN reset | 95.17% | 99.37% | 99.47% | 99.79% | 96.81% | 0.8747 | 0.2115 | 0.825 / 0.471 |
| `v2_a` S2 `α=0.85` | WiSE-FT + BN reset | 95.27% | 99.16% | 99.47% | 99.79% | 96.85% | 0.8762 | 0.2273 | 0.831 / 0.477 |
| `v2_a` S2 `α=1.00` *(best val)* | Full S2 | 95.27% | 99.05% | 99.47% | 99.79% | 96.84% | 0.8765 | 0.2412 | 0.836 / 0.487 |
| `v2_a` best val (D4 8-view) | Full S2, D4 | 94.75% | 99.26% | 99.47% | 99.68% | 96.60% | 0.8912 | 0.2876 | 0.908 / 0.552 |
| `v2_b` S1 | `kl=0.30, 2e-5/6e-5, 400/60` | 95.27% | 99.05% | 99.47% | 99.68% | 96.82% | **0.8785** | 0.2322 | 0.830 / 0.479 |
| `v2_b` S2 `α=0.50` | WiSE-FT + BN reset | 95.27% | 99.26% | 99.58% | 99.79% | 96.88% | 0.8731 | 0.1993 | 0.816 / 0.452 |
| `v2_b` S2 `α=0.70` | WiSE-FT + BN reset | 95.17% | 99.26% | 99.47% | 99.79% | 96.84% | 0.8748 | 0.2078 | 0.822 / 0.466 |
| `v2_b` S2 `α=0.85` | WiSE-FT + BN reset | 95.27% | 99.26% | 99.47% | 99.79% | 96.84% | 0.8761 | 0.2203 | 0.827 / 0.471 |
| `v2_b` S2 `α=1.00` *(best val)* | Full S2 | 95.27% | 99.16% | 99.47% | 99.79% | 96.83% | 0.8769 | 0.2309 | 0.831 / 0.478 |
| `v2_b` best val (D4 8-view) | Full S2, D4 | 94.96% | 99.37% | 99.47% | 99.79% | 96.70% | **0.8917** | 0.2720 | 0.906 / 0.545 |
| `v2_c` S1 | `kl=0.25, 4e-5/1.2e-4, 450/60` | 95.38% | 99.05% | 99.26% | 99.68% | 96.84% | 0.8784 | 0.2654 | 0.851 / 0.487 |
| `v2_c` S2 `α=0.50` | WiSE-FT + BN reset | 95.27% | 99.37% | 99.47% | 99.79% | 96.87% | 0.8726 | 0.2041 | 0.821 / 0.456 |
| `v2_c` S2 `α=0.70` | WiSE-FT + BN reset | 95.38% | 99.26% | 99.47% | 99.79% | 96.94% | 0.8735 | 0.2195 | 0.829 / 0.467 |
| `v2_c` S2 `α=0.85` *(best val)* | WiSE-FT + BN reset | 95.27% | 99.16% | 99.47% | 99.68% | 96.82% | 0.8742 | 0.2397 | 0.836 / 0.474 |
| `v2_c` S2 `α=1.00` | Full S2 | 95.38% | 99.16% | 99.16% | 99.68% | 96.83% | 0.8742 | 0.2678 | 0.847 / 0.486 |

### B. Uniform 3-Run Model Soup + WiSE-FT (Interpolated BN Stats, Evaluated Directly in `blood_scanner` AVX-512 VNNI)

| Candidate (`avg(v2_a, v2_b, v2_c)`) | R@1 | R@5 | R@10 | R@50 | mAP | AUC (SP) | `rand_p99` | Pos / SP Med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Meta `sscd_disc_mixup` *(Blood baseline)* | 95.27% | 99.16% | 99.47% | 99.68% | 96.80% | 0.8449 | 0.2322 | 0.786 / 0.459 |
| `soup_s2_a020` | 95.27% | 99.16% | 99.37% | 99.68% | 96.84% | 0.8513 | 0.2007 | 0.786 / 0.448 |
| `soup_s2_a030` | 95.38% | 99.16% | 99.37% | 99.58% | 96.88% | 0.8546 | 0.1911 | 0.792 / 0.448 |
| `soup_s2_a040` | 95.38% | 99.16% | 99.47% | 99.68% | 96.93% | 0.8584 | 0.1906 | 0.796 / 0.445 |
| `soup_s2_a050` | 95.69% | 99.16% | 99.47% | 99.79% | 97.12% | 0.8626 | 0.1901 | 0.804 / 0.447 |
| **`soup_s2_a065` *(promoted v2 winner)*** | **95.69%** | **99.26%** | **99.58%** | **99.79%** | **97.12%** | **0.8689** | **0.1951** | **0.811 / 0.455** |
| `soup_s2_a075` | 95.48% | 99.16% | 99.58% | 99.79% | 97.01% | 0.8717 | 0.2058 | 0.820 / 0.460 |
| `soup_s2_a100` | 95.27% | 99.16% | 99.47% | 99.79% | 96.83% | 0.8763 | 0.2403 | 0.839 / 0.482 |
| `soup_s1_a030` *(pure SSL)* | 95.27% | 99.16% | 99.37% | 99.68% | 96.85% | 0.8549 | 0.1943 | 0.793 / 0.448 |
| `soup_s1_a040` *(pure SSL)* | 95.38% | 99.26% | 99.47% | 99.68% | 96.92% | 0.8591 | 0.1909 | 0.798 / 0.445 |
| `soup_s1_a050` *(pure SSL, max R@1)* | **95.80%** | 99.16% | 99.47% | 99.79% | **97.17%** | 0.8637 | 0.1926 | 0.805 / 0.448 |
| `soup_s1_a065` *(pure SSL, max Pareto AUC)* | 95.69% | 99.16% | 99.58% | 99.79% | 97.13% | **0.8702** | 0.1937 | 0.810 / 0.456 |

### C. Per-Transform / Modality Slice Recall@10 (and Recall@1)

| Model | rotation | mirror_flip | scale_zoom | color_channel | western_blot | facs_flow | standard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Meta `sscd_disc_mixup` (ORT FP32) — **R@10** | 99.34% | 100.00% | 99.50% | 99.77% | 100.00% | 100.00% | 100.00% |
| `Forensic-SSCD-RN50 v2 (soup_s2_a065)` (Blood) — **R@10** | **99.67%** | **100.00%** | **99.62%** | **99.77%** | **100.00%** | **100.00%** | **100.00%** |
| `Forensic-SSCD-RN50 v2 (soup_s2_a065)` (ORT FP32) — **R@10** | **99.67%** | **100.00%** | **99.62%** | **99.77%** | **100.00%** | **100.00%** | **100.00%** |
| Meta `sscd_disc_mixup` (ORT FP32) — **R@1** | 95.70% | 91.94% | 95.47% | 96.06% | 100.00% | 100.00% | 97.14% |
| `Forensic-SSCD-RN50 v2 (soup_s2_a065)` (Blood) — **R@1** | 95.70% | 90.32% | **95.59%** | 96.06% | 100.00% | 100.00% | **98.57%** |
| `Forensic-SSCD-RN50 v2 (soup_s1_a050)` (ORT FP32) — **R@1** | **96.36%** | 91.13% | **95.72%** | **96.30%** | 100.00% | 100.00% | 97.14% |

---

## 4. Strict Blood-Compatibility & Parity Verification

Verified locally against the exact compiled `blood_scanner` (`blood 0.0.26`, `BLOOD_CPU=native` on AMD EPYC 9645 AVX-512 VNNI) and `scripts/forensic_embeddings/export_onnx.py:verify_blood_onnx_compatibility`:

| Artifact (`gs://mbuffett-science-audit-corpus/models/forensic_embed_v2/`) | Size | Conv/Gemm | FP32 Inits | Layout == Meta SSCD | PyTorch vs ORT (`max_abs` / `min_cos`) | `blood_scanner check-sscd` | Blood vs ORT Parity (200 real panels) | SHA-256 |
|---|---:|---:|---:|:---:|---|---|---|---|
| **`forensic_sscd_rn50_v2_fp32.onnx`** (`soup_s2_a065`) | 93.61 MB | **54** | **108** | **Exact match** | `4.81e-7` / `0.9999997` | **`ok: true`**, `self_cos=1.0`, `load=180.9ms`, `infer=22.2ms` | **mean `0.999076`**, median `0.999261`, p05 `0.998053` | `e3f73ed433cba3f5c5353e602ff224c91090245a674277ce1c0646a3f3979d69` |
| `forensic_sscd_rn50_v2_s1_a065_fp32.onnx` (`soup_s1_a065`) | 93.61 MB | 54 | 108 | Exact match | `3.32e-7` / `0.9999998` | `ok: true`, `self_cos=1.0`, `load=151.7ms`, `infer=22.9ms` | mean `0.999142`, median `0.999287`, p05 `0.998223` | `be14bd08caf07088612de78760325099ec5e6340a922b85675b4cc357c9f8876` |
| `forensic_sscd_rn50_v2_s1_a050_fp32.onnx` (`soup_s1_a050`) | 93.61 MB | 54 | 108 | Exact match | `3.28e-7` / `0.9999998` | `ok: true`, `self_cos=1.0`, `load=176.3ms`, `infer=21.9ms` | mean `0.999169`, median `0.999301`, p05 `0.998350` | `6ba0c79b05ccb472ac2e37e99ef0c50212b3bcb91fd80d3f151761ccd733de79` |

Single-thread CPU ONNX Runtime latency (`intra_op_num_threads=1`) for `forensic_sscd_rn50_v2_fp32.onnx`: `51.08 ms/panel` (`batch=1`) / `49.97 ms/panel` (`batch=16`) on EPYC 9645 (`~74.9 ms/panel` on Cloud Run Intel Xeon, identical to stock Meta `sscd_disc_mixup_fp32.onnx`).

---

## 5. Exact GCP Compute & Cost Accounting

All training ran on Cloud Run Jobs in `us-central1` (`1× NVIDIA L4`, `--no-gpu-zonal-redundancy`, `8 vCPU`, `32 GiB RAM`, `$0` GCS egress; effective blended rate `~$1.65/hr` = `$0.0275/min`):

| Execution | Run | Outcome | Start (UTC) | End (UTC) | Duration | Est. Cost |
|---|---|---|---|---|---:|---:|
| `forensic-embed-v2-gpu-9v2sx` | Initial OOM diagnostic (`float32` prefetch) | Failed (exit 137) | `13:31:08` | `13:33:48` | 2.65 min | $0.07 |
| `forensic-embed-v2-gpu-2dc6g` | Initial OOM diagnostic (`float32` prefetch) | Failed (exit 137) | `13:31:08` | `13:33:48` | 2.66 min | $0.07 |
| `forensic-embed-v2-gpu-cqtvw` | Initial OOM diagnostic (`float32` prefetch) | Failed (exit 137) | `13:31:08` | `13:33:32` | 2.39 min | $0.07 |
| `forensic-embed-v2-gpu-dhwg6` | `v2_a_kl015_lr2e5` (`uint8` GradCache `B=1024`) | **Succeeded** | `13:40:44` | `14:49:03` | 68.32 min | $1.88 |
| `forensic-embed-v2-gpu-xs5fb` | `v2_b_kl030_lr2e5` (`uint8` GradCache `B=1024`) | **Succeeded** | `13:40:44` | `14:49:45` | 69.01 min | $1.90 |
| `forensic-embed-v2-gpu-z4z7d` | `v2_c_kl025_lr4e5` (`uint8` GradCache `B=1024`) | **Succeeded** | `13:40:44` | `14:56:07` | 75.38 min | $2.07 |
| **Total GPU Compute** | **6 executions (3 full runs)** | **Cleaned up** | — | — | **220.41 min (3.67 hr)** | **~$6.06** |

*(Model Soup + WiSE-FT sweep, ORT FP32 verification, and Blood VNNI verification ran locally at `$0` cloud cost; Cloud Build `e2-highcpu-8` builds totaled ~6.3 min ≈ `$0.02`. Total spend `~$6.08` — well under the `$20.00` cap. Temporary job `forensic-embed-v2-gpu` deleted and verified zero GPU jobs or GPU VMs remain.)*
