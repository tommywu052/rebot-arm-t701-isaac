#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/moveit_env.sh"
python3 "$project_dir/scripts/probe_moveit_future_wait.py"
