#!/usr/bin/env bash
# Usage: ./eval.sh {serve|generate|grade} [options]
# generate and grade use Python 3.12 from the active environment.
# serve uses vllm from PATH.
set -euo pipefail
client=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
    generate|grade) mode=$1; shift; exec "${DR_HORIZONS_EVAL_PYTHON:-python}" -m "dr_horizons.eval.$mode" "$@" ;;
    serve) shift; exec "$client/serve.sh" "$@" ;;
    ''|-h|--help) echo "Usage: ./eval.sh {serve|generate|grade} [options]" ;;
    *) echo "Unknown eval command: $1" >&2; exit 2 ;;
esac
