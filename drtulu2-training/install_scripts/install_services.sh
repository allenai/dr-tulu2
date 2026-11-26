#!/bin/sh
set -eu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends redis-server ripgrep jq pandoc gawk
rm -rf /var/lib/apt/lists/*
pip install --no-cache-dir -r /tmp/requirements-services.txt
install -d -o nobody -g nogroup /state
