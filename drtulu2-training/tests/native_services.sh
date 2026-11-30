#!/usr/bin/env bash
# Usage: bash tests/native_services.sh <scratch-directory>
set -euo pipefail
work=$(realpath "${1:?supply a scratch directory}")
cd "$(dirname "$0")/.."
uv venv --python 3.12 "$work/training"
export PATH="$work/training/bin:$PATH"
uv pip install --python "$work/training/bin/python" -r requirements-services.txt
: "${SERPER_API_KEY:?Export SERPER_API_KEY}" "${JINA_API_KEY:?Export JINA_API_KEY}"
export REGISTRY_PATH="head+sqlite://$work/head.sqlite3"
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait || true' EXIT
# Use a deployment-specific port in case the distro package started Redis on 6379.
literegistry redis --runtime=local --foreground=True --port=16379 --advertise_host=127.0.0.1 \
  --head_registry="sqlite://$work/head.sqlite3" & pids+=($!)
uvicorn gateway:create_app --factory --host 127.0.0.1 --port 1212 & pids+=($!)
DRTULU2_TERMINAL_REGISTRY="$REGISTRY_PATH" ./launch_terminals.sh & pids+=($!)
PYTHONPATH=../drtulu2-client python -m drtulu2.services.web_search --host=0.0.0.0 --port=1214 \
  --registry="$REGISTRY_PATH" --cache_ttl=0 & pids+=($!)
python tests/check_terminal_pool.py
python tests/smoke_web_services.py
literegistry summary --head_registry="sqlite://$work/head.sqlite3"
