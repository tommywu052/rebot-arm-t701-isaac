#!/usr/bin/env bash
# Run in WSL2 with NVIDIA Isaac-GR00T already synced at the pinned revision.
set -euo pipefail

DATASET="${1:?Usage: finetune_gr00t.sh DATASET CHECKPOINT_DIR [N1.7_REPOSITORY]}"
CHECKPOINTS="${2:?Provide a checkpoint output directory}"
GR00T_REPO="${3:-$HOME/t701-gr00t/upstream}"
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GR00T_REVISION=83485ee431d67abd90f3d7032e917df368bef05f
DATASET="$(realpath -e -- "$DATASET")"
CHECKPOINTS="$(realpath -m -- "$CHECKPOINTS")"
cd -- "$GR00T_REPO"
if [[ "$(git rev-parse HEAD)" != "$GR00T_REVISION" ]]; then
    echo "Expected NVIDIA Isaac-GR00T revision $GR00T_REVISION" >&2
    exit 1
fi
if [[ -z "${CUDA_HOME:-}" && -x "$HOME/t701-gr00t/toolchains/cuda-12.8/bin/nvcc" ]]; then
    export CUDA_HOME="$HOME/t701-gr00t/toolchains/cuda-12.8"
fi
PYTHON=.venv/bin/python
T701_GR00T_CAMERAS="$("$PYTHON" - "$DATASET" "${T701_GR00T_EXPECTED_EPISODES:-100}" <<'PY'
import json
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download

info = json.loads((Path(sys.argv[1]) / "meta" / "info.json").read_text())
expected = int(sys.argv[2])
if info["robot_type"] != "rebot_arm_t701" or info["total_episodes"] != expected:
    raise SystemExit(f"Expected an exported T701 dataset with {expected} successful episodes")
hf_hub_download("nvidia/Cosmos-Reason2-2B", "config.json")
modality = json.loads((Path(sys.argv[1]) / "meta" / "modality.json").read_text())
print(",".join(modality["video"]))
PY
)"
export T701_GR00T_CAMERAS

resume_args=()
if [[ "${T701_GR00T_RESUME:-0}" == 1 ]]; then
    resume_args+=(--resume-from-checkpoint)
fi
exec "$PYTHON" "$PROJECT/scripts/launch_gr00t_low_memory.py" \
    "${resume_args[@]}" \
    --base-model-path "${T701_GR00T_BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}" \
    --dataset-path "$DATASET" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$PROJECT/scripts/t701_gr00t_config.py" \
    --num-gpus 1 \
    --output-dir "$CHECKPOINTS" \
    --global-batch-size "${T701_GR00T_BATCH_SIZE:-4}" \
    --gradient-accumulation-steps "${T701_GR00T_ACCUMULATION_STEPS:-8}" \
    --max-steps "${T701_GR00T_MAX_STEPS:-2000}" \
    --save-steps "${T701_GR00T_SAVE_INTERVAL:-500}" \
    --save-total-limit 2 \
    --dataloader-num-workers 0
