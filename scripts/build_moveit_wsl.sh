#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/moveit_env.sh"
/usr/bin/python3 "$project_dir/scripts/prepare_moveit.py"
cd "$project_dir/ros2_ws"
/usr/bin/colcon build --executor sequential "$@" --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
