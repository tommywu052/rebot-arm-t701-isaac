#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
home="$HOME/t701-grounded"
mkdir -p "$home"
py="$home/.venv/bin/python"
if [[ ! -x "$py" ]]; then uv venv --python 3.11 "$home/.venv"; fi
uv pip install --python "$py" torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$py" 'transformers==4.57.6' 'numpy==1.26.4' 'pillow>=11,<13' 'scipy>=1.14,<1.17' 'timm==1.0.32'
download() {
  local url="https://huggingface.co/$1/resolve/$2" dest="$home/$3" expected="$4" file
  shift 4
  mkdir -p "$dest"
  for file in "$@" model.safetensors; do
    if [[ ! -s "$dest/$file" ]]; then
      curl -fsSL --retry 3 -o "$dest/$file.part" "$url/$file"
      mv "$dest/$file.part" "$dest/$file"
    fi
  done
  echo "$expected  $dest/model.safetensors" | sha256sum -c -
}
download IDEA-Research/grounding-dino-base 12bdfa3120f3e7ec7b434d90674b3396eccf88eb dino \
  5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21 \
  config.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt
download facebook/sam2.1-hiera-large 665f8e2ad61cf5f53d65644ff27c8ee525124610 sam2 \
  dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230 \
  config.json preprocessor_config.json processor_config.json
"$py" -c 'import torch; from transformers import Sam2Model, GroundingDinoForObjectDetection; assert torch.cuda.is_available()'
