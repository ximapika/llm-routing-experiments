#!/usr/bin/env bash
# Use the same A100 TP8 and LMCache configuration as W1, in a separate workspace.
set -euo pipefail
export LIVE_WORKLOAD=w2
exec bash "$(dirname "$0")/w1_node.sh" "$@"
