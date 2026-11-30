#!/usr/bin/env bash
# Usage: ./install_scripts/build_uv.sh
# Install the CUDA trainer into .prime-rl/.venv on this host.
set -euo pipefail
training=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout="$training/.prime-rl"
mkdir -p "$checkout"
"$training/install_scripts/checkout_prime_rl.sh" "$checkout"
cd "$checkout"
export UV_PROJECT_ENVIRONMENT="$checkout/.venv"
uv sync --python 3.12 --locked --no-dev --all-packages --group mamba-ssm \
    --extra flash-attn --extra flash-attn-3 --extra flash-attn-cute \
    --extra disagg --extra gpt-oss --extra quack
python="$UV_PROJECT_ENVIRONMENT/bin/python"
# A shallow submodule checkout lacks the release tags used by hatch-vcs.
wheels=$(mktemp -d)
trap 'rm -rf -- "$wheels"' EXIT
SETUPTOOLS_SCM_PRETEND_VERSION=0.2.2.dev49 uv build --python "$python" --no-sources --wheel --out-dir "$wheels" deps/verifiers
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.9.dev10 uv build --python "$python" --no-sources --wheel --out-dir "$wheels" deps/renderers
uv pip install --python "$python" --no-deps "$wheels"/verifiers-0.2.2.dev49-*.whl "$wheels"/renderers-0.1.9.dev10-*.whl "$training/../drtulu2-client"
uv pip install --python "$python" literegistry-tool-client==0.1.2
"$python" -c 'from drtulu2.training.environment import load_environment; from prime_rl.entrypoints.rl import main'
