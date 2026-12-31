#!/usr/bin/env bash
# End-to-end reproducible runner for the Scientific Image Forensics Retrieval
# Eval & Custom 512-D Embedding Model pipeline on GCP NVIDIA L4 GPUs in us-central1.
#
# Uses Cloud Run NVIDIA L4 GPU Jobs (`--gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy`),
# which sit in us-central1 next to GCS ($0 egress), bill per-second, and auto-terminate
# immediately upon completion (zero orphaned VMs). Also cleans up the job definition on EXIT.
set -euo pipefail

PROJECT="${GCP_PROJECT:-mbuffett-personal}"
REGION="${GCP_REGION:-us-central1}"
JOB_NAME="${JOB_NAME:-forensic-embed-gpu}"
IMAGE="${IMAGE:-us-central1-docker.pkg.dev/${PROJECT}/science-audit-private/forensic-embed-gpu:latest}"
SA="${SERVICE_ACCOUNT:-382778935041-compute@developer.gserviceaccount.com}"

build_image() {
  local ctx
  ctx=$(mktemp -d /tmp/forensic_gpu_ctx.XXXXXX)
  trap 'rm -rf "$ctx"' RETURN
  mkdir -p "$ctx/scripts"
  cp -r scripts/forensic_embeddings "$ctx/scripts/"
  cp scripts/forensic_embeddings/Dockerfile.gpu "$ctx/Dockerfile"
  gcloud builds submit "$ctx" \
    --project="$PROJECT" \
    --region="$REGION" \
    --machine-type=e2-highcpu-8 \
    --tag="$IMAGE"
}

deploy_job() {
  gcloud beta run jobs deploy "$JOB_NAME" \
    --project="$PROJECT" \
    --region="$REGION" \
    --image="$IMAGE" \
    --cpu=8 \
    --memory=32Gi \
    --gpu=1 \
    --gpu-type=nvidia-l4 \
    --no-gpu-zonal-redundancy \
    --service-account="$SA" \
    --max-retries=0 \
    --task-timeout=90m \
    --quiet
}

cleanup_job() {
  echo "[gcp] Deleting Cloud Run GPU job ${JOB_NAME}..."
  gcloud beta run jobs delete "$JOB_NAME" --project="$PROJECT" --region="$REGION" --quiet || true
}

MODE="${1:-all}"
if [[ "$MODE" == "build" || "$MODE" == "all" ]]; then
  build_image
  deploy_job
fi

if [[ "$MODE" == "prep" || "$MODE" == "all" ]]; then
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=prep_and_baselines,EVAL_GALLERY_SIZE=10000,TRAIN_PANELS_SIZE=80000" \
    --wait
fi

if [[ "$MODE" == "train" || "$MODE" == "all" ]]; then
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_model,TRAIN_ARCH=forensic_dinov2_small,TRAIN_BATCH_SIZE=160,TRAIN_MAX_STEPS_S1=3000,TRAIN_STEPS_S2=450,TRAIN_LR_BACKBONE=3e-5,TRAIN_LR_HEAD=5e-4,TRAIN_GRAD_CKPT=0,TRAIN_TAG_PREFIX=06" \
    --async
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_model,TRAIN_ARCH=forensic_sscd_rn50,TRAIN_BATCH_SIZE=160,TRAIN_MAX_STEPS_S1=3000,TRAIN_STEPS_S2=450,TRAIN_LR_BACKBONE=5e-5,TRAIN_LR_HEAD=2e-4,TRAIN_GRAD_CKPT=0,TRAIN_TAG_PREFIX=07" \
    --async
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_model,TRAIN_ARCH=forensic_dinov2_base,TRAIN_BATCH_SIZE=128,TRAIN_MAX_STEPS_S1=1800,TRAIN_STEPS_S2=400,TRAIN_LR_BACKBONE=2e-5,TRAIN_LR_HEAD=4e-4,TRAIN_GRAD_CKPT=1,TRAIN_TAG_PREFIX=08" \
    --wait
fi

if [[ "$MODE" == "train_v2" ]]; then
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_v2,V2_RUN_NAME=v2_a_kl015_lr2e5,V2_BATCH_SIZE=1024,V2_MICRO_BATCH=128,V2_PANELS_PER_PAPER=8,V2_STEPS_S1=400,V2_STEPS_S2=60,V2_LR_BACKBONE=2e-5,V2_LR_HEAD=6e-5,V2_KOLEO_WEIGHT=0.15,V2_REAL_FRAC=0.10" \
    --async
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_v2,V2_RUN_NAME=v2_b_kl030_lr2e5,V2_BATCH_SIZE=1024,V2_MICRO_BATCH=128,V2_PANELS_PER_PAPER=8,V2_STEPS_S1=400,V2_STEPS_S2=60,V2_LR_BACKBONE=2e-5,V2_LR_HEAD=6e-5,V2_KOLEO_WEIGHT=0.30,V2_REAL_FRAC=0.10" \
    --async
  gcloud beta run jobs execute "$JOB_NAME" --project="$PROJECT" --region="$REGION" \
    --update-env-vars="FORENSIC_STAGE=train_v2,V2_RUN_NAME=v2_c_kl025_lr4e5,V2_BATCH_SIZE=1024,V2_MICRO_BATCH=128,V2_PANELS_PER_PAPER=8,V2_STEPS_S1=450,V2_STEPS_S2=60,V2_LR_BACKBONE=4e-5,V2_LR_HEAD=1.2e-4,V2_KOLEO_WEIGHT=0.25,V2_REAL_FRAC=0.10" \
    --wait
fi

if [[ "$MODE" == "cleanup" ]]; then
  cleanup_job
fi
