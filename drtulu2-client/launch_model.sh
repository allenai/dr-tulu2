#!/usr/bin/env bash
# Usage: ./launch_model.sh {docker|apptainer} CHECKPOINT_DIR [vllm serve options]
set -euo pipefail
usage() { head -n 2 "$0" | tail -1 | cut -c3-; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -lt 2 || ! -d $2 ]]; then usage >&2; exit 2; fi
runtime=$1
checkpoint=$(realpath "$2")
shift 2
client=$(cd "$(dirname "$0")" && pwd)
case "$runtime" in
    docker) exec docker run --rm --network host --ipc=host --gpus "${DOCKER_GPUS:-device=0}" \
        -v "$checkpoint:/model:ro" drtulu2-inference /model "$@" ;;
    apptainer) exec apptainer exec --nv --bind "$checkpoint:/model:ro" --bind "$client/serve.sh:/serve.sh:ro" \
        "${DRTULU2_INFERENCE_SIF:-$client/drtulu2-inference.sif}" bash /serve.sh /model "$@" ;;
    *) usage >&2; exit 2 ;;
esac
