#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/moveit_env.sh"
python3 "$project_dir/scripts/check_moveit_skill_wsl.py"
