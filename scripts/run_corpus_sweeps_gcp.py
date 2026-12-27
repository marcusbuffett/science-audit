import argparse
import os
import re
import shlex
import subprocess
from datetime import UTC, datetime

PREFIX = "science-audit-sweep-"


def startup_script(args: argparse.Namespace) -> str:
    settings = {
        "NAME": args.name,
        "ZONE": args.zone,
        "PROJECT": args.project,
        "BUCKET": os.getenv("GCS_CORPUS_BUCKET", "mbuffett-science-audit-corpus"),
        "SQL_INSTANCE": os.getenv("CLOUD_SQL_INSTANCE", f"{args.project}:us-central1:science-audit-pg"),
        "DB_SECRET": os.getenv("DB_URL_SECRET", "science-audit-cloudrun-database-url"),
    }
    flags = ["--force"] if args.min_new_papers is None else ["--min-new-papers", str(args.min_new_papers)]
    if args.skip_cross_paper:
        flags.append("--skip-cross-paper")

    header = "\n".join(f"{key}={shlex.quote(value)}" for key, value in settings.items())
    return rf"""#!/usr/bin/env bash
set -euo pipefail
{header}

LOG=/var/log/corpus-sweep.log
ENV_FILE=/run/corpus-sweep.env
WORK_DIR=/var/tmp/corpus_sweep
finish() {{
    result=$?
    set +e
    if [[ -n "${{proxy_pid:-}}" ]]; then
        kill "$proxy_pid"
        wait "$proxy_pid"
    fi
    rm -f "$ENV_FILE"
    echo "Sweep exited with status $result at $(date -u +%FT%TZ)"
    exec >&3 2>&1
    timeout 120 gcloud storage cp "$LOG" "gs://$BUCKET/logs/corpus_sweeps/${{NAME}}.log"
    gcloud compute instances delete "$NAME" --project="$PROJECT" --zone="$ZONE" --quiet
    exit "$result"
}}
exec 3>&1
trap finish EXIT
umask 077
exec >>"$LOG" 2>&1
umask 022
export PATH="$PATH:/snap/bin"
if ! command -v gcloud >/dev/null; then
    snap install google-cloud-cli --classic
fi
echo "Starting $NAME at $(date -u +%FT%TZ)"
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
apt-get update -qq
apt-get install -y -qq git curl ca-certificates python3-venv docker.io >/dev/null
systemctl start docker
git clone --depth 1 --branch main https://github.com/marcusbuffett/science-audit.git /opt/science-audit
cd /opt/science-audit
git rev-parse HEAD
python3 -m venv .venv
.venv/bin/pip install -q -r batch_scanner/requirements.txt -r scripts/requirements.txt duckdb 'usearch>=2.15,<3' pandas pyreadstat
docker run --rm -v "$PWD:/build" -w /build rust:1-bookworm cargo build --locked --release -p science-audit-scanners

mkdir -p "$WORK_DIR" /cloudsql
.venv/bin/python - "$BUCKET" "$WORK_DIR" <<'PY'
import re
import sys
from pathlib import Path
from google.cloud import storage

for blob in storage.Client().list_blobs(sys.argv[1], prefix="state/corpus_sweeps/"):
    name = Path(blob.name).name
    if re.fullmatch(r"sweep_state\.json|v\d+_checked_\w+\.txt", name):
        blob.download_to_filename(Path(sys.argv[2]) / name)
PY

curl -fsSL -o /usr/local/bin/cloud-sql-proxy \
    https://storage.googleapis.com/cloud-sql-connectors/cloud-sql-proxy/v2.14.3/cloud-sql-proxy.linux.amd64
chmod +x /usr/local/bin/cloud-sql-proxy
cloud-sql-proxy --unix-socket /cloudsql "$SQL_INSTANCE" --max-connections 160 &
proxy_pid=$!
for _ in {{1..30}}; do
    [[ -S "/cloudsql/$SQL_INSTANCE/.s.PGSQL.5432" ]] && break
    sleep 1
done
[[ -S "/cloudsql/$SQL_INSTANCE/.s.PGSQL.5432" ]] || {{
    echo "Cloud SQL proxy failed to start"
    exit 1
}}

umask 077
url=$(gcloud secrets versions access latest --secret="$DB_SECRET" --project="$PROJECT")
printf 'DATABASE_URL=%s\n' "${{url:?Empty database URL}}" > "$ENV_FILE"
unset url
ln -s "$ENV_FILE" .env.local

result=0
.venv/bin/python scripts/run_corpus_sweeps.py --work-dir "$WORK_DIR" --min-free-ram-gb 8 {shlex.join(flags)} || result=$?
.venv/bin/python scripts/check_db_invariants.py --strict || result=$?
for file in "$WORK_DIR"/sweep_state.json "$WORK_DIR"/v*_checked_*.txt; do
    if [[ -f "$file" ]]; then
        gcloud storage cp "$file" "gs://$BUCKET/state/corpus_sweeps/"
    fi
done
exit "$result"
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a corpus sweep on a temporary Compute Engine VM")
    parser.add_argument("--project", default=os.getenv("GCP_PROJECT", "mbuffett-personal"))
    parser.add_argument("--zone", default="us-central1-a")
    parser.add_argument("--machine-type", default="e2-highmem-8")
    parser.add_argument("--disk-size-gb", type=int, default=200)
    parser.add_argument("--name", default=PREFIX + datetime.now(UTC).strftime("%Y%m%d-%H%M"))
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--spot", dest="model", action="store_const", const="SPOT", default="SPOT")
    model.add_argument("--on-demand", dest="model", action="store_const", const="STANDARD")
    parser.add_argument("--skip-cross-paper", action="store_true")
    parser.add_argument(
        "--min-new-papers", type=int, help="Use the runner's incremental threshold instead of forcing a sweep"
    )
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    compute = ["gcloud", "compute", "instances"]
    if args.status:
        status = subprocess.check_output(
            [
                *compute,
                "list",
                "--project",
                args.project,
                f"--filter=name~'^{PREFIX}' AND status:(PROVISIONING,STAGING,RUNNING)",
                "--format=table(name,zone.basename(),status,machineType.basename(),creationTimestamp)",
            ],
            text=True,
        )
        print(status.rstrip() or "No active sweep VMs.")
        return

    if not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", args.name):
        parser.error("invalid Compute Engine instance name")
    if args.disk_size_gb <= 0 or (args.min_new_papers is not None and args.min_new_papers < 0):
        parser.error("disk size must be positive and minimum new papers must be nonnegative")

    command = [
        *compute,
        "create",
        args.name,
        "--project",
        args.project,
        "--zone",
        args.zone,
        "--machine-type",
        args.machine_type,
        f"--provisioning-model={args.model}",
        "--instance-termination-action=DELETE",
        "--max-run-duration=8h",
        "--image-family=ubuntu-2404-lts-amd64",
        "--image-project=ubuntu-os-cloud",
        f"--boot-disk-size={args.disk_size_gb}GB",
        "--boot-disk-type=pd-balanced",
        "--boot-disk-auto-delete",
        "--service-account="
        + os.getenv("SPOT_SERVICE_ACCOUNT", "382778935041-compute@developer.gserviceaccount.com"),
        "--scopes=cloud-platform",
        "--metadata-from-file=startup-script=-",
        "--tags=science-audit-spot",
    ]
    script = startup_script(args)
    if args.dry_run:
        print(shlex.join(command) + " <<'STARTUP'")
        print(script, end="")
        print("STARTUP")
        return
    subprocess.run(command, input=script, text=True, check=True)


if __name__ == "__main__":
    main()
