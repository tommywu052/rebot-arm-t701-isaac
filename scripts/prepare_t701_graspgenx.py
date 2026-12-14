"""Derive a parallel-gripper swept interior from the existing T701 CAD tips."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
source = ROOT/'external/reBot-Arm-T701-SDK-main/T701-HT_URDF/urdf/T701-HT-gripper.urdf'
robot = ET.parse(source).getroot()
tips = []
for finger in 'AB':
    joint = robot.find(f"joint[@name='A_r_gripper{finger}']")
    origin = np.fromstring(joint.find('origin').get('xyz'), sep=' ')
    mesh = robot.find(f"link[@name='r_gripper{finger}_link']/collision/geometry/mesh")
    vertices = trimesh.load((source.parent/mesh.get('filename')).resolve()).vertices + origin
    # Only distal 25 mm contact section; proximal body is not an inner grasp volume.
    tip = vertices[vertices[:, 0] > vertices[:, 0].max()-.025]
    tips.append(tip)
low = np.max([v.min(axis=0) for v in tips], axis=0)
high = np.min([v.max(axis=0) for v in tips], axis=0)
contact_length = float(high[0]-low[0])
contact_thickness = float(high[2]-low[2])
center_x = float((high[0]+low[0])/2)
# G base at joint7, G = [vendor Y, vendor Z, vendor X].
canonical_from_tcp = np.eye(4)
canonical_from_tcp[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
canonical_from_tcp[:3, 3] = [0, 0, .180]
result = {'name': 't701_parallel', 'source': str(source.relative_to(ROOT)),
          'derivation': 'distal 25mm CAD contact sections + URDF slider axes; nominal gap 75mm',
          'sweep_volume': {'extents_open': [.075, contact_thickness, contact_length],
                           'offset_open': [0, 0, center_x],
                           'extents_mid': [.0375, contact_thickness, contact_length],
                           'offset_mid': [0, 0, center_x],
                           'gripper_type': 0, 'fingertip_depth': float(high[0])},
          'canonical_from_tcp': canonical_from_tcp.tolist()}
out = ROOT/'config/t701_graspgenx.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print(out)
