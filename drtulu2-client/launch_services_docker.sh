#!/usr/bin/env bash
# Serve BM25 and terminal on one port (SERVICE_PORT, default 1214) with Docker.
# Usage: ./launch_services_docker.sh <corpus-file> <bm25-index-dir>
#   1. Corpus file: JSONL documents or a SQLite byte-offset index (.sqlite or .sqlite3).
#   2. BM25 index directory: the Lucene index built for that same corpus.
#
# BrowseComp-Plus example (from drtulu2-client/):
#   ./launch_services_docker.sh ../corpus/browsecomp-plus/corpus.jsonl ../corpus/browsecomp-plus/bm25
#
# Docker builds the service image on launch. Both paths must be visible to the Docker daemon.

set -euo pipefail

context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$context/service_args.sh"

image=${DRTULU2_SERVICES_IMAGE:-$(docker build -q -t drtulu2-services:local "$context")}
container=$(docker run -d -p "127.0.0.1:$port:8000" \
    -v "$corpus_mount" -v "$index:/index:ro" \
    -e "DRTULU2_CORPUS=/corpus/$(basename -- "$corpus")" \
    -e DRTULU2_INDEX=/index -e TERMINAL_MAX_INPUT_CHARS "$image")
trap 'docker rm -f "$container" >/dev/null' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Waiting for the search and terminal service..."
while true; do
    state=$(docker inspect --format '{{.State.Status}} {{.State.Health.Status}}' "$container")
    case "$state" in
        'running healthy') break ;;
        'running starting') sleep 2 ;;
        *) docker logs --tail 80 "$container" >&2; exit 1 ;;
    esac
done
print_endpoints
docker wait "$container" >/dev/null &
wait "$!"
exit "$(docker inspect --format '{{.State.ExitCode}}' "$container")"
