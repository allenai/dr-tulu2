#!/usr/bin/env bash
# Usage: ./launch_services.sh uv|apptainer [--web]
# Run in the foreground. Ctrl-C stops the workers. Docker uses compose.yaml.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ ! $1 =~ ^(uv|apptainer)$ || ${2:---web} != --web ]]; then
    echo "Usage: $0 uv|apptainer [--web]" >&2
    exit 2
fi
if [[ ${2:-} == --web ]]; then
    : "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
fi
cd "$(dirname -- "$0")"
mkdir -p -m 700 head-state
export REGISTRY_PATH="head+sqlite://$PWD/head-state/head.sqlite3"
app_dir=$PWD
client_dir=$PWD/../drtulu2-client
runner=()
if [[ $1 == apptainer ]]; then
    runner=(apptainer exec --bind "$PWD/head-state:/state" "$PWD/drtulu2-gateway.sif")
    app_dir=/app
    client_dir=/app
    export REGISTRY_PATH=head+sqlite:///state/head.sqlite3
else
    if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
    uv pip install --python .venv/bin/python -r requirements-services.txt
    export PATH="$PWD/.venv/bin:$PATH"
fi
export DRTULU2_TERMINAL_REGISTRY="$REGISTRY_PATH"
pids=()
cleanup() {
    if (( ${#pids[@]} )); then kill "${pids[@]}" 2>/dev/null || true; wait || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${runner[@]}" literegistry redis --runtime=local --foreground=True --port="${REDIS_PORT:-6379}" \
    --advertise_host=127.0.0.1 --head_registry="${REGISTRY_PATH#head+}" & pids+=($!)
"${runner[@]}" python -m uvicorn --app-dir "$app_dir" gateway:create_app --factory --host 127.0.0.1 --port 1212 & pids+=($!)
"${runner[@]}" bash "$app_dir/launch_terminals.sh" "$client_dir" & pids+=($!)
if [[ ${2:-} == --web ]]; then
    "${runner[@]}" env PYTHONPATH="$client_dir" python -m drtulu2.services.web_search --host=0.0.0.0 --port=1214 \
        --registry="$REGISTRY_PATH" --cache_ttl=0 & pids+=($!)
fi
wait -n
exit 1
