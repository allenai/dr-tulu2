#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: deploy_slurm.sh CONFIG.toml NEW_SHARED_OUTPUT --image TRAINING.sif --partition NAME [--account NAME] [--time LIMIT] [--dry-run]"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
root=$(cd "$(dirname "$0")" && pwd)
source "$root/deployment/run_files.sh"
config=$(realpath -e -- "$1")
output=$(realpath -m -- "$2")
shift 2
image= partition= account= limit=
dry_run=false
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true; shift; continue ;;
        --image) image=$(realpath -e -- "${2:?missing SIF}") ;;
        --partition) partition=${2:?missing partition} ;;
        --account) account=${2:?missing account} ;;
        --time) limit=${2:?missing time limit} ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
: "${image:?Supply --image}" "${partition:?Supply --partition}"
[[ ! -e $output ]] || { echo "Choose a new output directory" >&2; exit 2; }
read_layout
cmd=(sbatch --parsable --exclusive "--nodes=$nodes" --ntasks-per-node=1 "--gpus-per-node=$gpus"
     "--partition=$partition" "--output=$output/slurm-%j.log")
if [[ -n $account ]]; then cmd+=("--account=$account"); fi
if [[ -n $limit ]]; then cmd+=("--time=$limit"); fi
step=(srun --kill-on-bad-exit=1 apptainer exec --nv --pwd /app --bind "$output:$output" "$image"
      bash "$output/launch/node.sh" "$output/launch/worker.py" "$output" "$train" "$nodes" "$gpus")
printf -v wrapped '%q ' "${step[@]}"
cmd+=(--wrap "exec $wrapped")
if $dry_run; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
stage_run "$root/deployment/slurm/node.sh"
"${cmd[@]}"
