#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
sdk_env="$HOME/.venvs/t701-sdk-py310"
sdk_root="$project_dir/external/reBot-Arm-T701-SDK-main"
python3 -m venv "$sdk_env"
"$sdk_env/bin/python" -m pip install --upgrade pip
"$sdk_env/bin/python" -m pip install "$sdk_root/motor_whl/hightorque_robot-1.2.0-cp310-cp310-linux_x86_64.whl"
"$sdk_env/bin/python" -m pip install -r "$sdk_root/requirements.txt"
mkdir -p "$project_dir/outputs/wsl-sdk"
"$sdk_env/bin/python" -m pip freeze > "$project_dir/outputs/wsl-sdk/requirements.lock.txt"
"$sdk_env/bin/python" -I -c "import hightorque_robot, pinocchio, osqp, numpy, scipy, yaml; print('T701 SDK native imports passed; Pinocchio',pinocchio.__version__)"
