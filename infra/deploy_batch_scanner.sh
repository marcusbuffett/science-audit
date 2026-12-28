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

GCP_PROJECT="${GCP_PROJECT:-mbuffett-personal}"
GCS_CORPUS_BUCKET="${GCS_CORPUS_BUCKET:-mbuffett-science-audit-corpus}"
region="${GCP_REGION:-us-central1}"
job="${BATCH_SCANNER_JOB:-science-audit-batch-scanner}"
registry="$region-docker.pkg.dev/$GCP_PROJECT/cloud-run-source-deploy"
image="$registry/$job:sscd-v14-$(date -u +%Y%m%d%H%M%S)"
base="$registry/science-audit-batch-scanner-base"

dry_run=false
rebuild=false
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=true ;;
    --rebuild-base) rebuild=true ;;
    *) echo "Usage: $0 [--dry-run] [--rebuild-base]" >&2; exit 2 ;;
  esac
done

BASE_HASH=$(
  find Cargo.toml Cargo.lock crates/scanners infra/Dockerfile.batch-scanner-base \
    infra/stage_batch_scanner.sh infra/batch_scanner.patch batch_scanner/requirements.txt \
    -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
)
base_image="$base:$BASE_HASH"
echo "Base image: $base_image"

show_command() {
  printf '%q ' "$@"
  printf '\n'
}

deploy() {
  if "$dry_run"; then
    show_command "$@"
  else
    "$@"
  fi
}

if ! "$rebuild"; then
  describe=(gcloud artifacts docker images describe "$base_image" --project "$GCP_PROJECT")
  if "$dry_run"; then show_command "${describe[@]}"; fi
  if result=$("${describe[@]}" 2>&1); then
    echo "Reusing existing base"
  elif [[ "$result" == *NOT_FOUND* || "$result" == *"Image not found."* ]]; then
    rebuild=true
  else
    echo "$result" >&2
    exit 1
  fi
fi

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
location=(--project "$GCP_PROJECT" --region "$region")

submit() {
  if "$dry_run"; then cat "$1/build.yaml"; fi
  deploy gcloud builds submit "$1" "${location[@]}" --config="$1/build.yaml" --substitutions="$2"
}

if "$rebuild"; then
  echo "Building patched Rust scanner, Python dependencies, GENCODE references and SSCD model"
  bash infra/stage_batch_scanner.sh "$stage/base"
  cp infra/Dockerfile.batch-scanner-base "$stage/base/Dockerfile"
  cp --parents batch_scanner/requirements.txt "$stage/base/"
  cat >"$stage/base/build.yaml" <<'YAML'
steps:
- name: gcr.io/cloud-builders/gsutil
  args: [cp, 'gs://${_CORPUS_BUCKET}/reference/gencode.v47.transcripts.fa.gz', 'gs://${_CORPUS_BUCKET}/reference/gencode.vM36.transcripts.fa.gz', 'gs://${_CORPUS_BUCKET}/models/sscd_disc_mixup_fp32.onnx', .]
- name: gcr.io/cloud-builders/docker
  args: [build, -t, '${_BASE_IMAGE}', -t, '${_LATEST}', .]
images: ['${_BASE_IMAGE}', '${_LATEST}']
options:
  machineType: E2_HIGHCPU_8
YAML
  submit "$stage/base" "_BASE_IMAGE=$base_image,_LATEST=$base:latest,_CORPUS_BUCKET=${GCS_CORPUS_BUCKET#gs://}"
fi

echo "Building and smoke-testing Python worker"
mkdir "$stage/worker"
cp infra/Dockerfile.batch-scanner "$stage/worker/Dockerfile"
cp --parents python/tools/{__init__,db,ingest}.py \
  python/tools/scanners/*.py batch_scanner/{*.py,detectors/*.py} "$stage/worker/"
cat >"$stage/worker/build.yaml" <<'YAML'
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, --build-arg, 'BASE_IMAGE=${_BASE_IMAGE}', -t, '${_IMAGE}', .]
images: ['${_IMAGE}']
options:
  machineType: E2_HIGHCPU_8
YAML
submit "$stage/worker" "_IMAGE=$image,_BASE_IMAGE=$base_image"
deploy gcloud run jobs update "$job" "${location[@]}" --image "$image"
echo "$image"
