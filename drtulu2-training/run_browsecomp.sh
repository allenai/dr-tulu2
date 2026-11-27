#!/usr/bin/env bash
# Usage: ./run_browsecomp.sh docker|apptainer [--dry-run]
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ ! $1 =~ ^(docker|apptainer)$ || ${2:---dry-run} != --dry-run ]]; then
    echo "Usage: $0 docker|apptainer [--dry-run]" >&2
    exit 2
fi
runtime=$1
shift
run=$(mktemp -d "$PWD/browsecomp-run.XXXXXX")
echo "Training output: $run/output"
args=(run_training.sh /opt/drtulu2/configs/testing/two-gpu.toml /runs/output "$@")
case "$runtime" in
    docker)
        exec docker run --rm --gpus '"device=0,1"' --ipc=host --network=host \
            --user "$(id -u):$(id -g)" -e HOME=/runs -e WANDB_MODE=disabled \
            -v "$run:/runs" \
            drtulu2-training:local "${args[@]}"
        ;;
    apptainer)
        exec apptainer run --nv --pwd /app --env WANDB_MODE=disabled \
            --bind "$run:/runs" drtulu2-training.sif "${args[@]}"
        ;;
esac
