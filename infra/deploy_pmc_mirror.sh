#!/usr/bin/env bash
set -euo pipefail

PROJECT="${GCP_PROJECT:-mbuffett-personal}"
REGION="${GCP_REGION:-us-central1}"
IMAGE="us-central1-docker.pkg.dev/${PROJECT}/cloud-run-source-deploy/science-audit-pmc-mirror:latest"
JOB_NAME="science-audit-pmc-mirror"
SA="${MIRROR_SA:-382778935041-compute@developer.gserviceaccount.com}"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/scripts"
cp infra/Dockerfile.pmc-mirror "$stage/Dockerfile"
cp scripts/mirror_pmc_s3.py "$stage/scripts/mirror_pmc_s3.py"

echo "Building ${IMAGE}..."
gcloud builds submit \
  --project="${PROJECT}" \
  --region="${REGION}" \
  --tag="${IMAGE}" \
  "$stage"

echo "Deploying Cloud Run Job ${JOB_NAME}..."
gcloud run jobs deploy "${JOB_NAME}" \
  --project="${PROJECT}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${SA}" \
  --cpu=4 \
  --memory=4Gi \
  --task-timeout=24h \
  --max-retries=2 \
  --tasks=80 \
  --args="--inventory-parquet=gs://mbuffett-pmc-mirror-core/inventory.parquet,--shard-start=0,--shard-end=9435,--papers-per-shard=1000,--bucket=mbuffett-pmc-mirror-core,--prefix=pmc_mirror,--supp-bucket=mbuffett-pmc-mirror-supp,--supp-prefix=pmc_mirror/supp_shards,--workers=24,--cloud-run-task"

echo "Done! Execute with:"
echo "  gcloud run jobs execute ${JOB_NAME} --project=${PROJECT} --region=${REGION} --async"
