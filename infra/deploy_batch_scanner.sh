#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .env.local ]]; then
  while IFS='=' read -r k v; do
    [[ "$k" =~ ^(GCP_PROJECT|GCP_REGION|GCS_CORPUS_BUCKET|BATCH_SCANNER_JOB|BLOOD_BATCH_SCANNER_JOB|BLOOD_CPU)$ ]] || continue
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
blood_job="${BLOOD_BATCH_SCANNER_JOB:-science-audit-batch-scanner-blood}"
blood_cpu="${BLOOD_CPU:-x86-64-v3}"
registry="$region-docker.pkg.dev/$GCP_PROJECT/cloud-run-source-deploy"
image="$registry/$job:blood-v1-$(date -u +%Y%m%d%H%M%S)"

dry_run=false
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=true ;;
    *) echo "Usage: $0 [--dry-run]" >&2; exit 2 ;;
  esac
done

deploy() {
  if "$dry_run"; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
location=(--project "$GCP_PROJECT" --region "$region")

cp infra/Dockerfile.batch-scanner-blood "$stage/Dockerfile"
cp Cargo.toml Cargo.lock "$stage/"
cp -r crates "$stage/crates"
mkdir -p "$stage/blood_scanner"
cp blood_scanner/package.blood "$stage/blood_scanner/"
cp -r blood_scanner/src "$stage/blood_scanner/src"
[[ -f blood_scanner/package.lock ]] && cp blood_scanner/package.lock "$stage/blood_scanner/"

cat >"$stage/build.yaml" <<'YAML'
steps:
- name: gcr.io/cloud-builders/gsutil
  args: [cp, 'gs://${_CORPUS_BUCKET}/reference/gencode.v47.transcripts.fa.gz', 'gs://${_CORPUS_BUCKET}/reference/gencode.vM36.transcripts.fa.gz', 'gs://${_CORPUS_BUCKET}/models/forensic_embed_v2/forensic_sscd_rn50_v2_fp32.onnx', .]
- name: gcr.io/cloud-builders/docker
  args: [build, '--build-arg', 'BLOOD_CPU=${_BLOOD_CPU}', -t, '${_IMAGE}', .]
images: ['${_IMAGE}']
options:
  machineType: E2_HIGHCPU_8
YAML

if "$dry_run"; then
  cat "$stage/build.yaml"
fi

deploy gcloud builds submit "$stage" "${location[@]}" \
  --config="$stage/build.yaml" \
  --substitutions="_IMAGE=$image,_CORPUS_BUCKET=${GCS_CORPUS_BUCKET#gs://},_BLOOD_CPU=$blood_cpu"

if gcloud run jobs describe "$job" "${location[@]}" >/dev/null 2>&1; then
  deploy gcloud run jobs update "$job" "${location[@]}" --image "$image"
else
  deploy gcloud run jobs create "$job" "${location[@]}" \
    --image "$image" \
    --cpu 1 \
    --memory 2Gi \
    --task-timeout 3600 \
    --max-retries 0 \
    --execution-environment gen2 \
    --service-account "382778935041-compute@developer.gserviceaccount.com" \
    --set-cloudsql-instances "mbuffett-personal:us-central1:science-audit-pg" \
    --set-secrets "DATABASE_URL=science-audit-cloudrun-database-url:latest"
fi

if [[ "$blood_job" != "$job" ]] && gcloud run jobs describe "$blood_job" "${location[@]}" >/dev/null 2>&1; then
  deploy gcloud run jobs update "$blood_job" "${location[@]}" --image "$image"
fi

echo "$image"
