#!/usr/bin/env bash
# Serve BM25 and terminal on one port (SERVICE_PORT, default 1214) with Apptainer.
# Usage: ./launch_services_apptainer.sh <corpus-file> <bm25-index-dir>
#   1. Corpus file: JSONL documents or a SQLite byte-offset index (.sqlite or .sqlite3).
#   2. BM25 index directory: the Lucene index built for that same corpus.
#
# BrowseComp-Plus example (from dr-horizons-client/):
#   ./launch_services_apptainer.sh ../corpus/browsecomp-plus/corpus.jsonl ../corpus/browsecomp-plus/bm25
#
# Apptainer needs dr-horizons.sif beside this script, or DR_HORIZONS_SIF set to its path.

set -euo pipefail

context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$context/service_args.sh"
image=${DR_HORIZONS_SIF:-$context/dr-horizons.sif}
if [[ ! -r $image ]]; then
    echo "Missing service image: $image. See README.md for the SIF build command." >&2
    exit 2
fi
command -v apptainer >/dev/null || { echo "apptainer is required" >&2; exit 1; }
command -v curl >/dev/null || { echo "curl is required for readiness checks" >&2; exit 1; }

apptainer exec --containall --cleanenv --pwd /app \
    --bind "$corpus_mount" --bind "$index:/index:ro" \
    --env "DR_HORIZONS_CORPUS=/corpus/$(basename -- "$corpus")" --env DR_HORIZONS_INDEX=/index \
    --env "TERMINAL_MAX_INPUT_CHARS=${TERMINAL_MAX_INPUT_CHARS:-33554432}" \
    --env "DR_HORIZONS_SERVICE_PORT=$port" "$image" \
    python -m uvicorn dr_horizons.services.bm25_server:create_app --factory --host 127.0.0.1 --port "$port" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while kill -0 "$pid" 2>/dev/null; do
    if curl -fs --max-time 3 "http://127.0.0.1:$port/health" >/dev/null; then
        print_endpoints
        break
    fi
    sleep 2
done
wait "$pid"
