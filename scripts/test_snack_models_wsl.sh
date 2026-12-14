#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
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
mkdir -p "$out"
"$py" "$project_dir/scripts/run_snack_foundation.py" stereo \
  --repo "$project_dir/external/FoundationStereo" --capture "$capture" \
  --checkpoint "$runtime_dir/stereo-weights/23-51-11/model_best_bp2.pth" \
  --output "$out/stereo"
"$py" - "$capture" "$out/stereo/depth_m.npy" <<'PY'
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from t701_pick.snack_segmentation import segment_snacks
capture=Path(sys.argv[1]); a=np.load(capture/'observation.npz'); depth=np.load(sys.argv[2])
np.save(capture/'selected_depth.npy',depth)
segments=segment_snacks(a['rgb'],depth,a['K'],a['world_from_optical'])
for name,row in segments.items():
    Image.fromarray(row['mask'].astype(np.uint8)*255).save(capture/(name+'_mask.png'))
print({name:row['pixels'] for name,row in segments.items()})
PY
while ! compgen -G "$project_dir/external/FoundationPose/mycpp/mycpp*.so" >/dev/null; do
  echo 'Waiting for native FoundationPose build'
  sleep 10
done
"$py" "$project_dir/scripts/run_snack_foundation.py" pose \
  --repo "$project_dir/external/FoundationPose" --capture "$capture" \
  --depth "$capture/selected_depth.npy" --mask "$capture/oreo_mask.png" --mask "$capture/chips_mask.png" \
  --output "$out/pose"
"$py" "$project_dir/scripts/run_t701_graspgenx.py" --capture "$capture" \
  --poses "$out/pose/report.json" --output "$out/graspgenx" \
  --checkpoint-root "$runtime_dir/graspgenx_checkpoints" --gripper "$project_dir/config/t701_graspgenx.json"
