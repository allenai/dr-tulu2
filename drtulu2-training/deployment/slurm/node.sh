#!/usr/bin/env bash
set -euo pipefail
export HORIZONS_NODE_RANK=${SLURM_PROCID:?missing Slurm task rank}
export HORIZONS_NODE_HOST=${SLURMD_NODENAME:-$(hostname)}
exec /app/.venv/bin/python "$@"
