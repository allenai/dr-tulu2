#!/usr/bin/env bash
# Run in a fresh Ubuntu 24.04 allocation as root.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends ca-certificates python3-venv openjdk-21-jdk-headless \
  redis-server redis-tools ripgrep jq pandoc gawk build-essential libgomp1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/bootstrap"
"$work/bootstrap/bin/pip" install 'uv==0.12.22'
export PATH="$work/bootstrap/bin:$PATH"
uv --version
bash "$repo/drtulu2-training/tests/native_services.sh" "$work"
bash "$repo/drtulu2-client/tests/native_services.sh" "$work"
