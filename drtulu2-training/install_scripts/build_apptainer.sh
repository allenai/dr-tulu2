#!/usr/bin/env bash
# Usage: ./install_scripts/build_apptainer.sh [output-directory]
# Build the training and service SIFs with Apptainer 1.5+ and a BuildKit-enabled builder.
set -euo pipefail
context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout=$(mktemp -d)
trap 'rm -rf -- "$checkout"' EXIT
"$context/install_scripts/checkout_prime_rl.sh" "$checkout"
mkdir -p -- "${1:-.}"
output=$(realpath -- "${1:-.}")
cd "$context"
apptainer build --build-arg "checkout=$checkout" "$output/drtulu2-training.sif" training.def
apptainer build "$output/drtulu2-gateway.sif" gateway.def
