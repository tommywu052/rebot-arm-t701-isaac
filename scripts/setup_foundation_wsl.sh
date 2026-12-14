#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
runtime_dir="$HOME/t701-vision"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$runtime_dir"
if [[ ! -x "$runtime_dir/.venv/bin/python" ]]; then
  uv venv --python 3.11 "$runtime_dir/.venv"
fi
py="$runtime_dir/.venv/bin/python"
uv pip install --python "$py" torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$py" numpy==1.26.4 scipy trimesh==4.5.3 omegaconf pillow imageio \
  opencv-python-headless==4.11.0.86 timm einops gdown open3d transformations \
  scikit-image scikit-learn matplotlib pandas==2.3.3 kornia ruamel.yaml h5py joblib psutil \
  warp-lang==1.9.1 pybind11 ninja cmake setuptools wheel diffusers addict tqdm pyyaml \
  yourdfpy pyrender pyopengl huggingface-hub msgpack msgpack-numpy pyzmq
uv pip install --python "$py" --no-deps -e "$project_dir/external/GraspGenX"
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export PATH="$CUDA_HOME/bin:$runtime_dir/.venv/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=8
uv pip install --python "$py" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae
uv pip install --python "$py" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git@590f1630a5c83e053d7f34af2b2c0b4cb3794282
cd "$project_dir/external/FoundationPose/mycpp"
cmake -S . -B "$runtime_dir/foundationpose-cpp" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$py" -DPYTHON_EXECUTABLE="$py" \
  -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)"
cmake --build "$runtime_dir/foundationpose-cpp" -j8
find "$runtime_dir/foundationpose-cpp" -maxdepth 2 -name '*.so' -exec cp '{}' . \;
export GRASPGENX_CHECKPOINT_DIR="$runtime_dir/graspgenx_checkpoints"
export GRASPGENX_GRIPPER_CFG_DIR="$project_dir/config"
"$py" -c 'import torch, importlib.metadata; print(torch.__version__, torch.cuda.get_device_name()); print("graspgenx", importlib.metadata.version("graspgenx"))'
