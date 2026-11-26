#!/usr/bin/env bash
# Build and serve the bundled demo corpus. Press Ctrl-C to stop.
set -euo pipefail

client=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
demo=$(mktemp -d)
trap 'rm -rf -- "$demo"' EXIT
cp "$client/tests/corpus.jsonl" "$demo/corpus.jsonl"

image=$(docker build -q -t drtulu2-services:local "$client")
docker run --rm --user "$(id -u):$(id -g)" -v "$demo:/corpus" "$image" \
    drtulu2.services.build_index /corpus/corpus.jsonl /corpus/bm25
DRTULU2_SERVICES_IMAGE="$image" "$client/launch_services_docker.sh" "$demo/corpus.jsonl" "$demo/bm25"
