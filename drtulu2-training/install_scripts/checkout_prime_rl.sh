#!/usr/bin/env bash
# Populate the supplied empty directory with the pinned fork and its submodules.
set -euo pipefail
checkout=${1:?Expected an empty checkout directory}
revision=171c669dac1c83b35559b4adbedf113569eb5579
git -C "$checkout" init -q
git -C "$checkout" fetch -q --depth=1 https://github.com/goncalorafaria/prime-rl.git "$revision"
git -C "$checkout" checkout -q --detach FETCH_HEAD
git -C "$checkout" -c url.https://github.com/.insteadOf=git@github.com: \
    submodule update --init --recursive --depth=1
