#!/usr/bin/env bash
# Start the training terminal pool on one host. Each worker registers its own port.
set -euo pipefail
replicas=${TERMINAL_REPLICAS:-32}
if [[ ! $replicas =~ ^[1-9][0-9]{0,4}$ ]] || (( 1220 + replicas - 1 > 65535 )); then
    echo "TERMINAL_REPLICAS must be between 1 and 64316" >&2
    exit 2
fi
app_dir=${1:-"$(dirname -- "$0")/../drtulu2-client"}
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((i=0; i<replicas; i++)); do
    port=$((1220 + i))
    DRTULU2_SERVICE_PORT=$port python -m uvicorn --app-dir "$app_dir" \
        drtulu2.services.terminal_app:create_terminal_app --factory --host 0.0.0.0 --port "$port" &
    pids+=("$!")
done
wait -n
exit 1
