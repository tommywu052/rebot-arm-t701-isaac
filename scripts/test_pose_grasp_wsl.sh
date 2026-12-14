#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
runtime_dir="$HOME/t701-vision"
py="$runtime_dir/.venv/bin/python"
export PYTHONPATH="$project_dir/external/FoundationPose/mycpp:$project_dir"
export XFORMERS_DISABLED=1
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=8
capture="${1:-$project_dir/outputs/snack-vision/capture}"
out="${2:-$project_dir/outputs/snack-vision/model-smoke}"
"$py" "$project_dir/scripts/run_snack_foundation.py" pose \
  --repo "$project_dir/external/FoundationPose" --capture "$capture" \
  --depth "$capture/selected_depth.npy" --mask "$capture/oreo_mask.png" --mask "$capture/chips_mask.png" \
  --output "$out/pose"
"$py" "$project_dir/scripts/run_t701_graspgenx.py" --capture "$capture" \
  --poses "$out/pose/report.json" --output "$out/graspgenx" \
  --checkpoint-root "$runtime_dir/graspgenx_checkpoints" --gripper "$project_dir/config/t701_graspgenx.json"
