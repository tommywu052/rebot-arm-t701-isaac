#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/moveit_env.sh"
mkdir -p "$project_dir/outputs/moveit-service"
ros2 launch t701_moveit_config move_group.launch.py > "$project_dir/outputs/moveit-service/move_group.log" 2>&1 &
planner_pid=$!
trap 'kill "$planner_pid" 2>/dev/null || true' EXIT
ros2 run t701_skills skill_server
