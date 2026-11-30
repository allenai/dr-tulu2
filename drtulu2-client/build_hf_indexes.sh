#!/usr/bin/env bash
# Usage: ./build_hf_indexes.sh docker|apptainer|python web|finance|science|all OUTPUT_DIR [--threads N]
# Build local BM25 indexes from Hugging Face corpus shards. Export HF_TOKEN for restricted datasets.
set -euo pipefail
usage() { sed -n '2,3s/^# //p' "$0"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 3 )) || [[ ! $1 =~ ^(docker|apptainer|python)$ || ! $2 =~ ^(web|finance|science|all)$ ]]; then
    usage >&2; exit 2
fi
runtime=$1
dataset=$2
output=$(realpath -m -- "$3")
shift 3
client=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
module=drtulu2.services.build_hf_indexes
mkdir -p -- "$output"
case "$runtime" in
    python)
        cd "$client"
        exec python -m "$module" "$dataset" "$output" "$@"
        ;;
    docker)
        cache=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}
        mkdir -p -- "$cache"
        exec docker run --rm --user "$(id -u):$(id -g)" \
            -e HF_TOKEN -e HOME=/tmp -e HF_HUB_CACHE=/hub -e HF_HUB_OFFLINE \
            -v "$(realpath "$cache"):/hub" -v "$output:/out" \
            "${DRTULU2_SERVICES_IMAGE:-drtulu2-services:local}" "$module" "$dataset" /out "$@"
        ;;
    apptainer)
        exec apptainer exec --bind "$output:/out" "${DRTULU2_SIF:-$client/drtulu2.sif}" \
            python -m "$module" "$dataset" /out "$@"
        ;;
esac
