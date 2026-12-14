#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
runtime_dir="$HOME/t701-vision"
mkdir -p "$runtime_dir/stereo-weights" "$project_dir/external/FoundationPose/learning/weights"
uvx --from gdown gdown --folder 'https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf' \
  -O "$runtime_dir/stereo-weights" > "$runtime_dir/stereo-download.log" 2>&1 &
stereo_pid=$!
uvx --from gdown gdown --folder 'https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i' \
  -O "$project_dir/external/FoundationPose/learning/weights" > "$runtime_dir/pose-download.log" 2>&1 &
pose_pid=$!
if [[ ! -d "$runtime_dir/graspgenx_checkpoints/.git" ]]; then
  git clone https://huggingface.co/adithyamurali/GraspGenXModel "$runtime_dir/graspgenx_checkpoints"
fi
wait "$stereo_pid"
wait "$pose_pid"
