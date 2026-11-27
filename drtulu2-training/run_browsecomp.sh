#!/usr/bin/env bash
# Usage: ./run_browsecomp.sh docker|apptainer HANDOFF_CHECKOUT [--dry-run]
set -euo pipefail
if (( $# < 2 || $# > 3 )) || [[ ! $1 =~ ^(docker|apptainer)$ || ${3:---dry-run} != --dry-run ]]; then
    echo "Usage: $0 docker|apptainer HANDOFF_CHECKOUT [--dry-run]" >&2
    exit 2
fi
runtime=$1
handoff=$(realpath -e -- "$2")
shift 2
test -f "$handoff/configs/experiments/search-agent-001/train.jsonl" || {
    echo "Missing BrowseComp training questions under $handoff" >&2
    exit 1
}
mount=/weka/stevenc/prime-rl
env_path="$mount/environments/search_agent:$mount/packages/prime-rl-common/src:$mount/deps/literegistry/literegistry_tool_client/src"
run=$(mktemp -d "$PWD/browsecomp-run.XXXXXX")
echo "Training output: $run/output"
args=(run_training.sh /opt/drtulu2/configs/testing/two-gpu.toml /runs/output "$@")
case "$runtime" in
    docker)
        exec docker run --rm --gpus '"device=0,1"' --ipc=host --network=host \
            --user "$(id -u):$(id -g)" -e HOME=/runs -e WANDB_MODE=disabled \
            -e PYTHONPATH="$env_path" -v "$handoff:$mount:ro" -v "$run:/runs" \
            drtulu2-training:local "${args[@]}"
        ;;
    apptainer)
        exec apptainer run --nv --pwd /app --env WANDB_MODE=disabled --env PYTHONPATH="$env_path" \
            --bind "$handoff:$mount:ro,$run:/runs" drtulu2-training.sif "${args[@]}"
        ;;
esac
