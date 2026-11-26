#!/usr/bin/env bash
# Usage: bash tests/native_services.sh <scratch-directory>
set -euo pipefail
work=$(realpath "${1:?supply a scratch directory}")
cd "$(dirname "$0")/.."
export JAVA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")
uv venv --python 3.12 "$work/client"
export PATH="$work/client/bin:$PATH"
uv pip install --python "$work/client/bin/python" --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install --python "$work/client/bin/python" 'literegistry[bm25]==1.0.63'
python -m drtulu2.services.build_index tests/corpus.jsonl "$work/bm25" --threads 1
python tests/smoke.py native --corpus tests/corpus.jsonl --index "$work/bm25" --expected-documents 2
