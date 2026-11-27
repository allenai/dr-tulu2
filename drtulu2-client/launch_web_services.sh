#!/usr/bin/env bash
# Usage: ./launch_web_services.sh {docker|apptainer}
# Export SERPER_API_KEY and JINA_API_KEY first. Ctrl-C stops both workers.
set -euo pipefail
case "${1:-}" in
    --help) sed -n '2,3s/^# //p' "$0"; exit 0 ;;
    docker|apptainer) ;;
    *) sed -n '2,3s/^# //p' "$0" >&2; exit 2 ;;
esac
[[ $# == 1 ]] || exit 2
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
client=$(cd "$(dirname "$0")" && pwd)
# Both runtimes share the host network. Keep the two worker lifetimes tied together.
workers=$(cat <<'WORKERS'
set -eu
python -m literegistry.services.search_server --host=127.0.0.1 --port=1214 \
    --registry=sqlite:///tmp/web-search.sqlite3 --cache_ttl=0 & search=$!
unset SERPER_API_KEY JINA_API_KEY
python -m uvicorn drtulu2.services.terminal_app:create_terminal_app --factory \
    --host 127.0.0.1 --port 1215 & terminal=$!
trap 'kill "$search" "$terminal" 2>/dev/null || true; wait || true' EXIT
trap "exit 130" INT
trap "exit 143" TERM
wait -n
exit 1
WORKERS
)
case "$1" in
    docker) exec docker run --rm --init --network host --no-healthcheck -e SERPER_API_KEY -e JINA_API_KEY \
        --entrypoint bash drtulu2-services:local -c "$workers" ;;
    apptainer) exec apptainer exec --contain "${DRTULU2_SIF:-$client/drtulu2.sif}" bash -c "$workers" ;;
esac
