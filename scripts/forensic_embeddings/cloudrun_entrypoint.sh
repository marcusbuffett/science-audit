#!/usr/bin/env bash
set -euo pipefail

STAGE="${FORENSIC_STAGE:-prep_and_baselines}"
WORK="/tmp/work"
DATA="${WORK}/data"
OUT="${WORK}/out"
MODELS="${WORK}/models"
GCS_EVAL="gs://mbuffett-science-audit-corpus/evals/forensic_img_eval_v1"
GCS_MODELS="gs://mbuffett-science-audit-corpus/models/forensic_embed_v1"

mkdir -p "$DATA" "$OUT/eval" "$OUT/ckpts" "$OUT/onnx" "$MODELS"

echo "[entrypoint] STAGE=${STAGE} UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h /tmp

gcs_cp_down() {
  python3 - "$1" "$2" <<'PY'
import sys
from google.cloud import storage
uri, dst = sys.argv[1], sys.argv[2]
bkt, _, obj = uri[5:].partition("/")
storage.Client().bucket(bkt).blob(obj).download_to_filename(dst, timeout=600)
print(f"[gcs] downloaded {uri} -> {dst}", flush=True)
PY
}

gcs_cp_up() {
  python3 - "$1" "$2" <<'PY'
import sys
from google.cloud import storage
src, uri = sys.argv[1], sys.argv[2]
bkt, _, obj = uri[5:].partition("/")
storage.Client().bucket(bkt).blob(obj).upload_from_filename(src, timeout=600)
print(f"[gcs] uploaded {src} -> {uri}", flush=True)
PY
}

download_and_unpack() {
  local uri="$1"
  local tmp_tar="${WORK}/$(basename "$uri")"
  gcs_cp_down "$uri" "$tmp_tar"
  tar -xf "$tmp_tar" -C "$DATA"
  rm -f "$tmp_tar"
}

if [[ "$STAGE" == "prep_and_baselines" || "$STAGE" == "baselines_only" ]]; then
  download_and_unpack "${GCS_EVAL}/db_pairs_v1.tar"
  gcs_cp_down "gs://mbuffett-science-audit-corpus/models/sscd_disc_mixup_fp32.onnx" "${MODELS}/sscd_disc_mixup_fp32.onnx"

  if [[ "$STAGE" == "prep_and_baselines" ]]; then
    python3 scripts/forensic_embeddings/build_eval_and_train_data.py extract-pmc \
      --out-dir "$DATA" \
      --excluded-json "${DATA}/excluded_paper_ids.json" \
      --eval-gallery-size "${EVAL_GALLERY_SIZE:-10000}" \
      --train-panels-size "${TRAIN_PANELS_SIZE:-80000}" \
      --same-paper-neg-pairs 1000 \
      --max-side 384 \
      --jpeg-quality 90 \
      --workers 8 \
      --upload-eval-gcs "$GCS_EVAL" \
      --upload-train-gcs "$GCS_EVAL"

    # Free training panels from tmpfs before baseline eval so RAM stays tiny
    rm -rf "${DATA}/train_panels" "${DATA}/train_panels.jsonl"
  else
    download_and_unpack "${GCS_EVAL}/eval_gallery_v1.tar"
  fi

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" --out-json "${OUT}/eval/01_sscd_1view.json" \
    --label "sscd_disc_mixup (1-view)" --kind sscd_gpu_1view \
    --onnx-path "${MODELS}/sscd_disc_mixup_fp32.onnx" --bench-cpu-onnx

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" --out-json "${OUT}/eval/02_sscd_d4.json" \
    --label "sscd_disc_mixup (D4 8-view)" --kind sscd_gpu_d4 \
    --onnx-path "${MODELS}/sscd_disc_mixup_fp32.onnx" --bench-cpu-onnx

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" --out-json "${OUT}/eval/03_dinov2_small_1view.json" \
    --label "DINOv2-small (1-view)" --kind dinov2_small_1view \
    --export-temp-onnx "${MODELS}/dinov2_small_raw.onnx" --bench-cpu-onnx

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" --out-json "${OUT}/eval/04_dinov2_small_d4_clahe.json" \
    --label "DINOv2-small (D4 CLAHE, prod)" --kind dinov2_small_d4_clahe \
    --onnx-path "${MODELS}/dinov2_small_raw.onnx" --bench-cpu-onnx

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" --out-json "${OUT}/eval/05_dinov2_base_1view.json" \
    --label "DINOv2-base (1-view)" --kind dinov2_base_1view \
    --export-temp-onnx "${MODELS}/dinov2_base_raw.onnx" --bench-cpu-onnx

  for jf in "${OUT}"/eval/*.json; do
    gcs_cp_up "$jf" "${GCS_MODELS}/eval_reports/$(basename "$jf")"
  done
  echo "[entrypoint] prep_and_baselines COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

if [[ "$STAGE" == "train_model" ]]; then
  ARCH="${TRAIN_ARCH:?Set TRAIN_ARCH}"
  RUN_NAME="${TRAIN_RUN_NAME:-${ARCH}}"
  BATCH_SIZE="${TRAIN_BATCH_SIZE:-160}"
  MAX_STEPS_S1="${TRAIN_MAX_STEPS_S1:-3500}"
  STEPS_S2="${TRAIN_STEPS_S2:-450}"
  LR_BB="${TRAIN_LR_BACKBONE:-5e-5}"
  LR_HEAD="${TRAIN_LR_HEAD:-5e-4}"
  KOLEO_W="${TRAIN_KOLEO_WEIGHT:-0.05}"
  QUEUE_SIZE="${TRAIN_QUEUE_SIZE:-0}"
  STRONG_PROB="${TRAIN_STRONG_PROB:-0.85}"
  REAL_FRAC="${TRAIN_REAL_FRAC:-0.25}"
  GRAD_CKPT="${TRAIN_GRAD_CKPT:-0}"
  TAG_PREFIX="${TRAIN_TAG_PREFIX:-06}"

  download_and_unpack "${GCS_EVAL}/db_pairs_v1.tar"
  download_and_unpack "${GCS_EVAL}/eval_gallery_v1.tar"
  download_and_unpack "${GCS_EVAL}/train_panels_v1.tar"
  gcs_cp_down "gs://mbuffett-science-audit-corpus/models/sscd_disc_mixup_fp32.onnx" "${MODELS}/sscd_disc_mixup_fp32.onnx"

  df -h /tmp

  EXTRA_ARGS=()
  if [[ "$GRAD_CKPT" == "1" ]]; then
    EXTRA_ARGS+=(--grad-checkpointing)
  fi

  python3 scripts/forensic_embeddings/train_forensic_embedder.py \
    --data-dir "$DATA" \
    --out-dir "${OUT}/ckpts" \
    --arch "$ARCH" \
    --batch-size "$BATCH_SIZE" \
    --panels-per-paper 4 \
    --epochs-stage1 10 \
    --max-steps-stage1 "$MAX_STEPS_S1" \
    --steps-stage2 "$STEPS_S2" \
    --lr-backbone "$LR_BB" \
    --lr-head "$LR_HEAD" \
    --tau 0.05 \
    --koleo-weight "$KOLEO_W" \
    --queue-size "$QUEUE_SIZE" \
    --strong-prob "$STRONG_PROB" \
    --real-frac "$REAL_FRAC" \
    --num-workers 4 \
    "${EXTRA_ARGS[@]}"

  # Free training panels from tmpfs before ONNX export & eval
  rm -rf "${DATA}/train_panels" "${DATA}/train_panels.jsonl"

  python3 scripts/forensic_embeddings/export_onnx.py \
    --ckpt "${OUT}/ckpts/${ARCH}_stage2.pt" \
    --out "${OUT}/onnx/${RUN_NAME}_fp32.onnx" \
    --compare-onnx "${MODELS}/sscd_disc_mixup_fp32.onnx" \
    --report-json "${OUT}/eval/onnx_${RUN_NAME}.json"

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${TAG_PREFIX}_${RUN_NAME}_s1.json" \
    --label "${RUN_NAME} S1 (1-view)" \
    --kind trained_ckpt_1view \
    --ckpt-path "${OUT}/ckpts/${ARCH}_stage1.pt"

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${TAG_PREFIX}b_${RUN_NAME}_s2.json" \
    --label "${RUN_NAME} S2 (1-view)" \
    --kind trained_ckpt_1view \
    --ckpt-path "${OUT}/ckpts/${ARCH}_stage2.pt" \
    --onnx-path "${OUT}/onnx/${RUN_NAME}_fp32.onnx" \
    --bench-cpu-onnx

  # Also evaluate S2 with D4 8-view to quantify how close 1-view gets to full D4 invariance
  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${TAG_PREFIX}c_${RUN_NAME}_s2_d4.json" \
    --label "${RUN_NAME} S2 (D4 8-view)" \
    --kind trained_ckpt_d4 \
    --ckpt-path "${OUT}/ckpts/${ARCH}_stage2.pt" \
    --onnx-path "${OUT}/onnx/${RUN_NAME}_fp32.onnx" \
    --bench-cpu-onnx

  gcs_cp_up "${OUT}/onnx/${RUN_NAME}_fp32.onnx" "${GCS_MODELS}/${RUN_NAME}_fp32.onnx"
  gcs_cp_up "${OUT}/ckpts/${ARCH}_stage2.pt" "${GCS_MODELS}/ckpts/${RUN_NAME}_stage2.pt"
  for jf in "${OUT}"/eval/*.json; do
    gcs_cp_up "$jf" "${GCS_MODELS}/eval_reports/$(basename "$jf")"
  done
  echo "[entrypoint] train_model ${RUN_NAME} COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

if [[ "$STAGE" == "train_v2" ]]; then
  GCS_MODELS_V2="gs://mbuffett-science-audit-corpus/models/forensic_embed_v2"
  RUN_NAME="${V2_RUN_NAME:-v2_default}"
  BATCH_SIZE="${V2_BATCH_SIZE:-1024}"
  MICRO_BATCH="${V2_MICRO_BATCH:-128}"
  PANELS_PER_PAPER="${V2_PANELS_PER_PAPER:-8}"
  STEPS_S1="${V2_STEPS_S1:-400}"
  STEPS_S2="${V2_STEPS_S2:-60}"
  LR_BB="${V2_LR_BACKBONE:-2e-5}"
  LR_HEAD="${V2_LR_HEAD:-6e-5}"
  LR_S2_MULT="${V2_LR_S2_MULT:-0.30}"
  WD="${V2_WEIGHT_DECAY:-1e-4}"
  BN_MOM="${V2_BN_MOMENTUM:-0.01}"
  KOLEO_W="${V2_KOLEO_WEIGHT:-0.25}"
  STRONG_PROB="${V2_STRONG_PROB:-0.72}"
  REAL_FRAC="${V2_REAL_FRAC:-0.10}"
  WISE_ALPHAS="${V2_WISE_ALPHAS:-0.5,0.7,0.85,1.0}"
  SEED="${V2_SEED:-42}"
  ARCH="forensic_sscd_rn50_v2"

  download_and_unpack "${GCS_EVAL}/db_pairs_v1.tar"
  download_and_unpack "${GCS_EVAL}/eval_gallery_v1.tar"
  download_and_unpack "${GCS_EVAL}/train_panels_v1.tar"
  gcs_cp_down "gs://mbuffett-science-audit-corpus/models/sscd_disc_mixup_fp32.onnx" "${MODELS}/sscd_disc_mixup_fp32.onnx"

  df -h /tmp

  python3 scripts/forensic_embeddings/train_forensic_sscd_v2.py \
    --data-dir "$DATA" \
    --out-dir "${OUT}/ckpts" \
    --batch-size "$BATCH_SIZE" \
    --micro-batch "$MICRO_BATCH" \
    --panels-per-paper "$PANELS_PER_PAPER" \
    --steps-stage1 "$STEPS_S1" \
    --steps-stage2 "$STEPS_S2" \
    --lr-backbone "$LR_BB" \
    --lr-head "$LR_HEAD" \
    --lr-stage2-mult "$LR_S2_MULT" \
    --weight-decay "$WD" \
    --bn-momentum "$BN_MOM" \
    --tau 0.05 \
    --koleo-weight "$KOLEO_W" \
    --strong-prob "$STRONG_PROB" \
    --real-frac "$REAL_FRAC" \
    --wise-alphas "$WISE_ALPHAS" \
    --seed "$SEED" \
    --num-workers 4

  # Free training panels from tmpfs before ONNX export & locked eval
  rm -rf "${DATA}/train_panels" "${DATA}/train_panels.jsonl"

  # Export best-by-val checkpoint to Blood-compatible FP32 ONNX & verify strictly against Meta SSCD layout
  python3 scripts/forensic_embeddings/export_onnx.py \
    --ckpt "${OUT}/ckpts/${ARCH}_best_val.pt" \
    --out "${OUT}/onnx/${RUN_NAME}_best_val_fp32.onnx" \
    --compare-onnx "${MODELS}/sscd_disc_mixup_fp32.onnx" \
    --blood-check \
    --report-json "${OUT}/eval/onnx_${RUN_NAME}_best_val.json"

  # Evaluate Stage 1 on locked eval
  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${RUN_NAME}_s1.json" \
    --label "${RUN_NAME} S1 (1-view)" \
    --kind trained_ckpt_1view \
    --ckpt-path "${OUT}/ckpts/${ARCH}_stage1.pt"

  # Evaluate every WiSE-FT alpha (0.5, 0.7, 0.85, 1.0=S2) honestly on locked eval
  for ck in "${OUT}"/ckpts/${ARCH}_s2_wise_a*.pt; do
    base=$(basename "$ck" .pt)
    tag="${base#${ARCH}_}"
    python3 scripts/forensic_embeddings/eval_retrieval.py \
      --data-dir "$DATA" \
      --out-json "${OUT}/eval/${RUN_NAME}_${tag}.json" \
      --label "${RUN_NAME} ${tag} (1-view)" \
      --kind trained_ckpt_1view \
      --ckpt-path "$ck"
  done

  # Also evaluate best-by-val with D4 8-view + CPU ONNX latency
  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${RUN_NAME}_best_val_1view.json" \
    --label "${RUN_NAME} best_val (1-view)" \
    --kind trained_ckpt_1view \
    --ckpt-path "${OUT}/ckpts/${ARCH}_best_val.pt" \
    --onnx-path "${OUT}/onnx/${RUN_NAME}_best_val_fp32.onnx" \
    --bench-cpu-onnx

  python3 scripts/forensic_embeddings/eval_retrieval.py \
    --data-dir "$DATA" \
    --out-json "${OUT}/eval/${RUN_NAME}_best_val_d4.json" \
    --label "${RUN_NAME} best_val (D4 8-view)" \
    --kind trained_ckpt_d4 \
    --ckpt-path "${OUT}/ckpts/${ARCH}_best_val.pt"

  # Upload reports, ONNX, and checkpoints to GCS under runs/${RUN_NAME}/
  gcs_cp_up "${OUT}/ckpts/val_sweep.json" "${GCS_MODELS_V2}/runs/${RUN_NAME}/val_sweep.json"
  gcs_cp_up "${OUT}/onnx/${RUN_NAME}_best_val_fp32.onnx" "${GCS_MODELS_V2}/runs/${RUN_NAME}/${RUN_NAME}_best_val_fp32.onnx"
  for ck in "${OUT}"/ckpts/*.pt; do
    gcs_cp_up "$ck" "${GCS_MODELS_V2}/runs/${RUN_NAME}/ckpts/$(basename "$ck")"
  done
  for jf in "${OUT}"/eval/*.json; do
    gcs_cp_up "$jf" "${GCS_MODELS_V2}/runs/${RUN_NAME}/eval_reports/$(basename "$jf")"
  done
  echo "[entrypoint] train_v2 ${RUN_NAME} COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

echo "Unknown FORENSIC_STAGE=${STAGE}" >&2
exit 1
