#!/usr/bin/env bash
# Usage: BEAKER_TRAINING_IMAGE=<image-id> ./deploy_beaker.sh CONFIG.toml NEW_WEKA_OUTPUT [--dry-run]
set -euo pipefail
if (( $# < 2 || $# > 3 )) || [[ ${3:---dry-run} != --dry-run ]]; then
    echo "Usage: $0 CONFIG.toml NEW_WEKA_OUTPUT [--dry-run]" >&2
    exit 2
fi
: "${BEAKER_TRAINING_IMAGE:?Export the ID of the built DR Tulu 2 training image}"
root=$(cd "$(dirname "$0")" && pwd)
source "$root/deployment/run_files.sh"
config=$(realpath -e -- "$1")
export output
output=$(realpath -m -- "$2")
experiment="$root/deployment/beaker/$(basename "$config" .toml).yaml"
[[ $output == /weka/* && ! -e $output ]] || { echo "Choose a new run directory under /weka" >&2; exit 2; }
rendered=$(yq '(.. | select(tag == "!!str")) |= envsubst(nu)' "$experiment")
if [[ ${3:-} == --dry-run ]]; then printf '%s\n' "$rendered"; exit 0; fi
stage_run "$root/deployment/beaker/node.sh"
printf '%s\n' "$rendered" > "$output/launch/beaker-experiment.yaml"
beaker experiment create "$output/launch/beaker-experiment.yaml" --workspace ai2/oe-agents-holmes
