#!/usr/bin/env bash
# Usage: ./run_eval.sh {docker|apptainer} generate BENCHMARK CHECKPOINT_DIR RUN_DIR [options]
#        ./run_eval.sh {docker|apptainer} grade RUN_DIR [options]
set -euo pipefail
usage() { sed -n '2,3s/^# //p' "$0"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -lt 3 ]]; then usage >&2; exit 2; fi
runtime=$1
action=$2
shift 2
client=$(cd "$(dirname "$0")" && pwd)
mounts=()
args=()
case "$action" in
    generate)
        if [[ $# -lt 3 || ! -d $2 ]]; then usage >&2; exit 2; fi
        benchmark=$1
        mounts+=("$(realpath "$2"):/model:ro")
        run_dir=$(realpath -m "$3")
        if [[ -e $run_dir ]]; then echo "Choose a fresh run directory: $run_dir" >&2; exit 2; fi
        mkdir -p "$(dirname "$run_dir")"
        args+=(--benchmark "$benchmark" --model /model --output "/runs/$(basename "$run_dir")")
        if [[ $benchmark != browsecomp-plus ]]; then args+=(--terminal-url http://127.0.0.1:1215); fi
        shift 3 ;;
    grade)
        if [[ ! -d $1 ]]; then echo "Run directory does not exist: $1" >&2; exit 2; fi
        run_dir=$(realpath "$1")
        args+=(--input-dir "/runs/$(basename "$run_dir")")
        shift ;;
    *) usage >&2; exit 2 ;;
esac
mounts+=("$(dirname "$run_dir"):/runs")
case "$runtime" in
    docker)
        flags=(--rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp)
        for mount in "${mounts[@]}"; do flags+=(-v "$mount"); done
        if [[ $action == grade ]]; then flags+=(-e OPENAI_API_KEY); fi
        exec docker run "${flags[@]}" --entrypoint /app/eval.sh drtulu2-services:local "$action" "${args[@]}" "$@" ;;
    apptainer)
        flags=()
        for mount in "${mounts[@]}"; do flags+=(--bind "$mount"); done
        exec apptainer exec "${flags[@]}" "${DRTULU2_SIF:-$client/drtulu2.sif}" /app/eval.sh "$action" "${args[@]}" "$@" ;;
    *) usage >&2; exit 2 ;;
esac
