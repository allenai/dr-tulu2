#!/usr/bin/env bash
# Run from any checkout. Requires the Beaker CLI and jq.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/repo"
# Snapshot only the source and fixtures used by the job.
files=(
  tests/run_cpu_services.sh
  drtulu2-client/drtulu2/{__init__.py,services}
  drtulu2-client/tests/{native_services.sh,smoke.py,corpus.jsonl}
  drtulu2-training/{gateway.py,requirements-services.txt,launch_terminals.sh}
  drtulu2-training/tests/{native_services.sh,smoke_web_services.py,check_terminal_pool.py}
)
tar --exclude=__pycache__ -cf - "${files[@]}" | tar -xf - -C "$stage/repo"
name="drtulu2-cpu-test-$(date -u +%Y%m%d-%H%M%S)-$$"
beaker dataset create "$stage/repo" --name "$name" --workspace ai2/oe-agents --budget ai2/oe-omai
owner=$(beaker account whoami --format json | jq -er '.[0].name')
id=$(beaker dataset inspect "$owner/$name" --format json | jq -er 'if type=="array" then .[0].id else .id end')
sed "s/SOURCE_DATASET_ID/$id/" tests/jupiter.yaml > "$stage/job.yaml"
beaker experiment create "$stage/job.yaml" --workspace ai2/oe-agents
