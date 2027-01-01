#!/usr/bin/env bash
# Launch a single high-CPU GCE Spot VM in us-central1 to run the batch_scanner
# Docker image across N parallel single-threaded workers against Cloud SQL.
#
# Cost: n2-highcpu-64 Spot in us-central1 is ~$0.33/hr (~15-20x cheaper per
# scanned paper than Cloud Run Jobs), with an automatic self-delete safety cap
# and automatic self-delete when the queue drains.
set -euo pipefail

PROJECT="${GCP_PROJECT:-mbuffett-personal}"
ZONE="${SPOT_ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
VM_NAME="${SPOT_VM_NAME:-science-audit-spot-scanner}"
MACHINE_TYPE="${SPOT_MACHINE_TYPE:-n2-highcpu-32}"
WORKERS="${SPOT_WORKERS:-28}"
SCAN_MODE="${BATCH_SCAN_MODE:-normal}"
CORPUS_FILTER="${BATCH_CORPUS_FILTER:-all}"
MAX_PAPERS="${BATCH_MAX_PAPERS:-50000}"
CLAIM_SIZE="${BATCH_CLAIM_SIZE:-20}"
MAX_HOURS="${SPOT_MAX_HOURS:-8}"
PUBLISHER_MIN_INTERVAL="${PUBLISHER_MIN_INTERVAL_SEC:-0}"
MIN_PRIORITY="${BATCH_MIN_PRIORITY:-}"
VM_TAG="${SPOT_VM_TAG:-science-audit-spot}"
CORPUS_BUCKET="${GCS_CORPUS_BUCKET:-mbuffett-science-audit-corpus}"
NO_EMIT_INDEXES="${BATCH_NO_EMIT_INDEXES:-0}"
DEFAULT_NUMERIC_INDEX_GCS="gs://${CORPUS_BUCKET}/numeric_index/shards"
DEFAULT_PANEL_INDEX_GCS="gs://${CORPUS_BUCKET}/panel_index/shards_sscd_v2"
case "${SCAN_MODE}" in
  panel_index_backfill|images_only)
    DEFAULT_NUMERIC_INDEX_GCS=""
    ;;
  v16_rescan|v16_numeric_index)
    DEFAULT_PANEL_INDEX_GCS=""
    ;;
esac
if [[ "${NO_EMIT_INDEXES}" == "1" || "${NO_EMIT_INDEXES}" == "true" ]]; then
  NUMERIC_INDEX_GCS=""
  PANEL_INDEX_GCS=""
else
  NUMERIC_INDEX_GCS="${BATCH_EMIT_NUMERIC_INDEX_GCS-${DEFAULT_NUMERIC_INDEX_GCS}}"
  PANEL_INDEX_GCS="${BATCH_EMIT_PANEL_INDEX_GCS-${DEFAULT_PANEL_INDEX_GCS}}"
fi
IMAGE="${BATCH_SCANNER_IMAGE:-}"
SQL_INSTANCE="${CLOUD_SQL_INSTANCE:-mbuffett-personal:us-central1:science-audit-pg}"
DB_SECRET="${DB_URL_SECRET:-science-audit-cloudrun-database-url}"
SERVICE_ACCOUNT="${SPOT_SERVICE_ACCOUNT:-382778935041-compute@developer.gserviceaccount.com}"

if [[ -z "$IMAGE" ]]; then
  IMAGE="$(gcloud run jobs describe science-audit-batch-scanner \
    --project "$PROJECT" --region "${CLOUD_RUN_REGION:-us-central1}" \
    --format='value(spec.template.spec.template.spec.containers[0].image)')"
fi
: "${IMAGE:?Could not resolve BATCH_SCANNER_IMAGE}"

STARTUP_FILE="$(mktemp)"
trap 'rm -f "$STARTUP_FILE"' EXIT

cat >"$STARTUP_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/spot-scanner.log) 2>&1

echo "=== Spot Scanner Boot \$(date -u +%FT%TZ) ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq docker.io curl ca-certificates >/dev/null
systemctl start docker

# Install Cloud SQL Auth Proxy
curl -fsSL -o /usr/local/bin/cloud-sql-proxy \
  https://storage.googleapis.com/cloud-sql-connectors/cloud-sql-proxy/v2.14.3/cloud-sql-proxy.linux.amd64
chmod +x /usr/local/bin/cloud-sql-proxy

mkdir -p /cloudsql /var/log/workers
chmod 777 /cloudsql
/usr/local/bin/cloud-sql-proxy --unix-socket /cloudsql "${SQL_INSTANCE}" --max-connections 160 &
PROXY_PID=\$!

# Wait for unix socket
for _ in \$(seq 1 30); do
  if [[ -S "/cloudsql/${SQL_INSTANCE}/.s.PGSQL.5432" ]]; then
    break
  fi
  sleep 1
done

# Configure Artifact Registry auth & pull scanner image
IMAGE_HOST="${IMAGE%%/*}"
gcloud auth configure-docker "\${IMAGE_HOST}" --quiet
docker pull "${IMAGE}"

# Fetch DATABASE_URL directly from Secret Manager into a root-only env file (never in VM metadata)
umask 077
ENV_FILE=/run/scanner.env
{
  printf 'DATABASE_URL=%s\n' "\$(gcloud secrets versions access latest --secret=${DB_SECRET} --project=${PROJECT})"
  printf 'BATCH_SCAN_MODE=%s\n' "${SCAN_MODE}"
  printf 'BATCH_CORPUS_FILTER=%s\n' "${CORPUS_FILTER}"
  printf 'BATCH_MAX_PAPERS=%s\n' "${MAX_PAPERS}"
  printf 'BATCH_CLAIM_SIZE=%s\n' "${CLAIM_SIZE}"
  printf 'BATCH_RUST_THREADS=1\n'
  printf 'BLOOD_THREADS=1\n'
  printf 'PUBLISHER_MIN_INTERVAL_SEC=%s\n' "${PUBLISHER_MIN_INTERVAL}"
  printf 'BATCH_SOFT_DEADLINE_SEC=%s\n' "\$(( ${MAX_HOURS} * 3600 - 300 ))"
  printf 'CLOUD_RUN_TASK_COUNT=%s\n' "${WORKERS}"
  if [[ -n "${MIN_PRIORITY}" ]]; then
    printf 'BATCH_MIN_PRIORITY=%s\n' "${MIN_PRIORITY}"
  fi
  if [[ -n "${NUMERIC_INDEX_GCS}" ]]; then
    printf 'BATCH_EMIT_NUMERIC_INDEX_GCS=%s\n' "${NUMERIC_INDEX_GCS}"
  fi
  if [[ -n "${PANEL_INDEX_GCS}" ]]; then
    printf 'BATCH_EMIT_PANEL_INDEX_GCS=%s\n' "${PANEL_INDEX_GCS}"
  fi
  printf 'BATCH_JOB_ID=spot-%s-%s\n' "${VM_NAME}" "\$(date -u +%Y%m%d%H%M)"
} > "\$ENV_FILE"

echo "Launching ${WORKERS} parallel workers (mode=${SCAN_MODE}, filter=${CORPUS_FILTER}, min_priority=${MIN_PRIORITY:-0}, max_hours=${MAX_HOURS})..."
PIDS=()
for i in \$(seq 0 \$(( ${WORKERS} - 1 ))); do
  docker run --rm \
    --name "scanner-\${i}" \
    --env-file "\$ENV_FILE" \
    -e "CLOUD_RUN_TASK_INDEX=\${i}" \
    -v /cloudsql:/cloudsql \
    --tmpfs /tmp:rw,size=2g \
    "${IMAGE}" > "/var/log/workers/worker-\${i}.log" 2>&1 &
  PIDS+=(\$!)
  # Slight stagger to avoid connection burst on boot
  sleep 0.2
done

# Wait for all workers to finish draining queue or hit soft deadline
FAILURES=0
for pid in "\${PIDS[@]}"; do
  wait "\$pid" || FAILURES=\$((FAILURES + 1))
done

rm -f "\$ENV_FILE"
kill "\$PROXY_PID" 2>/dev/null || true
echo "=== Spot Scanner Finished \$(date -u +%FT%TZ) (worker_nonzero=\${FAILURES}) ==="

# Auto-delete self so the VM never sits idle burning money
gcloud compute instances delete "${VM_NAME}" --project "${PROJECT}" --zone "${ZONE}" --quiet || poweroff
EOF

echo "Launching Spot VM ${VM_NAME} (${MACHINE_TYPE}, ${WORKERS} workers, mode=${SCAN_MODE}, filter=${CORPUS_FILTER}, min_priority=${MIN_PRIORITY:-0}, max_hours=${MAX_HOURS})..."
echo "Image: ${IMAGE}"

gcloud compute instances create "${VM_NAME}" \
  --project "${PROJECT}" \
  --zone "${ZONE}" \
  --machine-type "${MACHINE_TYPE}" \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --max-run-duration="${MAX_HOURS}h" \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=50GB \
  --boot-disk-type=pd-balanced \
  --boot-disk-auto-delete \
  --service-account="${SERVICE_ACCOUNT}" \
  --scopes=cloud-platform \
  --metadata-from-file="startup-script=${STARTUP_FILE}" \
  --tags="${VM_TAG}"

echo "Spot VM launched! Monitor with:"
echo "  gcloud compute ssh ${VM_NAME} --project ${PROJECT} --zone ${ZONE} --command 'tail -n 40 /var/log/spot-scanner.log; docker ps | wc -l'"
