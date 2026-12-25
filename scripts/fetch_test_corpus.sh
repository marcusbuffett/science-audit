#!/usr/bin/env bash
# Copy the private files behind the real-paper tests (@pytest.mark.corpus) into
# the gitignored data/ folders. Reads the bucket, never writes to it.
#   GCS_CORPUS_BUCKET=<bucket> bash scripts/fetch_test_corpus.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export BUCKET="gs://${GCS_CORPUS_BUCKET:?set GCS_CORPUS_BUCKET}"

fetch() {
  local dir object
  dir=$(dirname "$1")
  object=${1#python/}
  mkdir -p "$dir"
  gcloud storage cp -r --no-clobber --no-user-output-enabled "$BUCKET/${object#data/}" "$dir/" ||
    { echo "failed: $1" >&2; return 1; }
}
export -f fetch
xargs -P 6 -d '\n' -I{} bash -c 'fetch "$1"' _ {} < scripts/test_corpus.txt
