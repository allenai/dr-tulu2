#!/usr/bin/env bash
set -euo pipefail
export HORIZONS_NODE_RANK=${BEAKER_REPLICA_RANK:?missing Beaker replica rank}
export HORIZONS_NODE_HOST=${BEAKER_NODE_HOSTNAME:-$(hostname)}
exec /app/.venv/bin/python "$@"
