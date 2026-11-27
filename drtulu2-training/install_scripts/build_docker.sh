#!/usr/bin/env bash
# Usage: ./install_scripts/build_docker.sh [training-image-tag]
# Build the trainer and gateway Docker images.
set -euo pipefail
context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout=$(mktemp -d)
trap 'rm -rf -- "$checkout"' EXIT
"$context/install_scripts/checkout_prime_rl.sh" "$checkout"
docker build -f "$checkout/Dockerfile.cuda" -t drtulu2-prime-rl:171c669da \
    --build-arg VERIFIERS_PRETEND_VERSION=0.2.2.dev49 \
    --build-arg RENDERERS_PRETEND_VERSION=0.1.9.dev10 "$checkout"
docker build -f "$context/Dockerfile" -t "${1:-drtulu2-training:local}" "$context/.."
docker build -f "$context/Dockerfile.gateway" -t drtulu2-gateway:local "$context/.."
