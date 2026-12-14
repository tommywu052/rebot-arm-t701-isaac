#!/usr/bin/env bash
# Install an isolated ROS overlay without repairing unrelated host GPU packages.
set -euo pipefail
owner="${SUDO_USER:-$(id -un)}"
owner_home="$(getent passwd "$owner" | cut -d: -f6)"
[[ -n "$owner_home" ]] || { echo "No home directory for $owner" >&2; exit 1; }
overlay="$owner_home/t701-moveit-deps"
mkdir -p "$overlay/debs/partial"
python3 - "$overlay/status" <<'PY'
from pathlib import Path
import sys
blocks = Path('/var/lib/dpkg/status').read_text().split('\n\n')
kept = []
for block in blocks:
    if block.startswith('Package: libnvidia-compute-580\n'):
        block = '\n'.join('Status: install ok installed' if line.startswith('Status:') else line
                          for line in block.splitlines() if not line.startswith('Depends:'))
    if block.startswith('Package: nvidia-firmware-580-580.178.04\n'):
        block = block.replace('Status: install ok unpacked', 'Status: install ok installed')
    kept.append(block)
Path(sys.argv[1]).write_text('\n\n'.join(kept))
PY
apt-get -y --download-only -o "Dir::State::status=$overlay/status" \
  -o "Dir::Cache::archives=$overlay/debs" install \
  ros-humble-moveit-ros-move-group ros-humble-moveit-planners-ompl \
  ros-humble-moveit-kinematics ros-humble-moveit-msgs ros-humble-srdfdom \
  ros-humble-ompl ros-humble-ruckig ros-humble-moveit-simple-controller-manager
for deb in "$overlay"/debs/*.deb; do dpkg-deb -x "$deb" "$overlay/root"; done
python3 - "$overlay/root" <<'PY'
from pathlib import Path
import re, sys
root = Path(sys.argv[1])
for path in (root/'opt/ros/humble').rglob('*.cmake'):
    before = path.read_text()
    def relocate(match):
        candidate = root / match[0].lstrip('/')
        return str(candidate) if candidate.exists() else match[0]
    after = re.sub(r'/opt/ros/humble/[A-Za-z0-9_./+\-]+', relocate, before)
    if after != before:
        path.write_text(after)
PY
chown -R "$owner:$(id -gn "$owner")" "$overlay"
