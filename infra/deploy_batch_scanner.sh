#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Load non-secret deploy settings from .env.local if present and not already set.
if [[ -f .env.local ]]; then
  while IFS='=' read -r k v; do
    [[ "$k" =~ ^(GCP_PROJECT|GCP_REGION|GCS_CORPUS_BUCKET|BATCH_SCANNER_JOB)$ ]] || continue
    v="${v%$'\r'}"
    v="${v#\"}"
    v="${v%\"}"
    v="${v#\'}"
    v="${v%\'}"
    [[ -z "${!k:-}" ]] && export "$k=$v"
  done < .env.local
fi

project="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
: "${project:?Set GCP_PROJECT (or configure a default gcloud project)}"
corpus_bucket="${GCS_CORPUS_BUCKET:?Set GCS_CORPUS_BUCKET (e.g. your-science-audit-corpus)}"
corpus_bucket="${corpus_bucket#gs://}"
region="${GCP_REGION:-us-central1}"
job="${BATCH_SCANNER_JOB:-science-audit-batch-scanner}"
image="$region-docker.pkg.dev/$project/cloud-run-source-deploy/$job:v14-$(date -u +%Y%m%d%H%M%S)"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
# Only send scanner sources. In particular exclude .env, corpora and receipts.
bash infra/stage_batch_scanner.sh "$stage"
cp infra/Dockerfile.batch-scanner "$stage/Dockerfile"
cp --parents python/tools/{__init__,db,ingest}.py \
  python/tools/scanners/*.py batch_scanner/{requirements.txt,*.py,detectors/*.py} "$stage/"
cat >"$stage/build.yaml" <<'YAML'
steps:
- name: gcr.io/cloud-builders/gsutil
  args: [cp, 'gs://${_CORPUS_BUCKET}/reference/gencode.v47.transcripts.fa.gz', 'gs://${_CORPUS_BUCKET}/reference/gencode.vM36.transcripts.fa.gz', .]
- name: gcr.io/cloud-builders/docker
  args: [build, -t, '${_IMAGE}', .]
images: ['${_IMAGE}']
options:
  machineType: E2_HIGHCPU_8
YAML
gcloud builds submit "$stage" --project "$project" --region "$region" --config="$stage/build.yaml" --substitutions="_IMAGE=$image,_CORPUS_BUCKET=$corpus_bucket"
gcloud run jobs update "$job" --project "$project" --region "$region" --image "$image"
echo "$image"
