#!/usr/bin/env bash
# System ROS and extracted, isolated MoveIt dependencies; never source SDK venv.
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
deps="$HOME/t701-moveit-deps/root"
export AMENT_PREFIX_PATH="$deps/opt/ros/humble:$AMENT_PREFIX_PATH"
export CMAKE_PREFIX_PATH="$deps/opt/ros/humble:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$deps/opt/ros/humble/lib:$deps/opt/ros/humble/lib/x86_64-linux-gnu:$deps/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export PYTHONPATH="$deps/opt/ros/humble/lib/python3.10/site-packages:$deps/opt/ros/humble/local/lib/python3.10/dist-packages:$deps/usr/lib/python3/dist-packages:$PYTHONPATH"
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export T701_PROJECT_ROOT="$project_dir"
export T701_CUMOTION_HOST="$(ip -4 route show default | awk 'NR==1 {print $3}')"
if [[ -f "$project_dir/ros2_ws/install/setup.bash" ]]; then source "$project_dir/ros2_ws/install/setup.bash"; fi
export PYTHONPATH="$project_dir:$PYTHONPATH"
