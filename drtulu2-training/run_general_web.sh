#!/usr/bin/env bash
# Usage: ./run_general_web.sh docker|apptainer|uv [--dry-run]
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ ! $1 =~ ^(docker|apptainer|uv)$ || ${2:---dry-run} != --dry-run ]]; then
    echo "Usage: $0 docker|apptainer|uv [--dry-run]" >&2
    exit 2
fi
runtime=$1
shift
run=$(mktemp -d "$PWD/general-web-run.XXXXXX")
echo "Training output: $run/output"
args=(run_training.sh /opt/drtulu2/configs/testing/two-gpu.toml /runs/output "$@")
case "$runtime" in
    uv)
        training=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
        checkout="$training/.prime-rl"
        if [[ ! -x "$checkout/.venv/bin/rl" ]]; then
            echo "First run $training/install_scripts/build_uv.sh" >&2
            exit 1
        fi
        export PATH="$checkout/.venv/bin:$PATH" VIRTUAL_ENV="$checkout/.venv"
        export WANDB_MODE=disabled DRTULU2_DATA_DIR="$training/data"
        cd "$checkout"
        exec "$training/run_training.sh" "$training/configs/testing/two-gpu.toml" "$run/output" "$@"
        ;;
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
