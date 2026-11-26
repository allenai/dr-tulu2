#!/usr/bin/env bash
# Install goncalorafaria/prime-rl and its matching configs, Verifiers and renderers for CPU eval.
set -euo pipefail
python=${VIRTUAL_ENV:?Activate a Python 3.12 virtual environment first}/bin/python
client=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
revision=171c669dac1c83b35559b4adbedf113569eb5579
repository=${PRIME_RL_REPOSITORY:-https://github.com/goncalorafaria/prime-rl.git}
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
git init --quiet "$build/source"
git -C "$build/source" fetch --quiet --depth=1 --no-tags "$repository" "$revision"
git -C "$build/source" checkout --quiet --detach "$revision"
cd "$build/source"
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth=1 -- deps/renderers deps/verifiers
for project in . packages/prime-rl-configs; do
    uv build --python "$python" --no-sources --wheel --out-dir "$build/wheels" "$project"
done
SETUPTOOLS_SCM_PRETEND_VERSION=0.2.2.dev49 uv build --python "$python" --no-sources --wheel --out-dir "$build/wheels" deps/verifiers
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.9.dev10 uv build --python "$python" --no-sources --wheel --out-dir "$build/wheels" deps/renderers
cd "$build"
# The Prime-RL wheel also declares training dependencies. Install just the
# dependencies used by the CPU rollout client and post-hoc grader here.
uv pip install --python "$python" --no-deps "$build"/wheels/prime_rl-*.whl
uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
uv pip install --python "$python" "$build"/wheels/{prime_rl_configs,verifiers,renderers}-*.whl \
    --constraint "$client/requirements.txt"
