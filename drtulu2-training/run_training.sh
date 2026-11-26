#!/usr/bin/env bash
# Usage: run_training.sh CONFIG.toml OUTPUT_DIR [Prime-RL options, e.g. --dry-run]
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 CONFIG.toml OUTPUT_DIR [Prime-RL options]" >&2
    exit 2
fi
config=$(realpath -e -- "$1")
output=$(realpath -m -- "$2")
shift 2
exec rl @ "$config" --output-dir "$output" "$@"
