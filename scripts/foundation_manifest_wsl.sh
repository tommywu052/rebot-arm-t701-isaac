#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
runtime_dir="$HOME/t701-vision"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
"$runtime_dir/.venv/bin/python" - "$project_dir" "$runtime_dir" <<'PY'
from pathlib import Path
from importlib.metadata import version
import hashlib,json,subprocess,sys
import torch
project,runtime=map(Path,sys.argv[1:])
packages=['torch','torchvision','numpy','pandas','warp-lang','nvdiffrast','pytorch3d','trimesh','diffusers','graspgenx']
commits={name:subprocess.check_output(['git','-C',str(project/'external'/name),'rev-parse','HEAD'],text=True).strip() for name in ('FoundationStereo','FoundationPose','GraspGenX')}
weights=list((runtime/'stereo-weights/23-51-11').glob('*.pth'))+list((runtime/'graspgenx_checkpoints/release').glob('*/*.pth'))+list((project/'external/FoundationPose/learning/weights').glob('*/*.pth'))
hashes={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in weights}
report={'packages':{p:version(p) for p in packages},'source_commits':commits,'weight_sha256':hashes,
        'gpu':torch.cuda.get_device_name(),'driver_library':'/usr/lib/wsl/lib','cuda':torch.version.cuda}
(project/'outputs/snack-sorting/environment.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
PY
