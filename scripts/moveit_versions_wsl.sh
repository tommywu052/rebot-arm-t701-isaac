#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/moveit_env.sh"
python3 - <<'PY'
from pathlib import Path
import json, os, platform, xml.etree.ElementTree as ET
from ament_index_python.packages import get_package_share_directory
result = {'python': platform.python_version(), 'ROS_DISTRO': os.environ['ROS_DISTRO'],
          'ROS_DOMAIN_ID': os.environ['ROS_DOMAIN_ID'], 'packages': {}}
for name in ['moveit_core', 'moveit_ros_move_group', 'moveit_planners_ompl', 'ompl',
             't701_interfaces', 't701_moveit_config', 't701_skills']:
    share = Path(get_package_share_directory(name))
    result['packages'][name] = {'version': ET.parse(share / 'package.xml').getroot().findtext('version'), 'share': str(share)}
text = json.dumps(result, indent=2)
(Path(os.environ['T701_PROJECT_ROOT']) / 'outputs/moveit-service/versions.txt').write_text(text)
print(text)
PY
