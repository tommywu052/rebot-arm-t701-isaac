"""Fit native cuMotion spheres and generate T701 open/held XRDF variants."""
from pathlib import Path
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import yaml
import cumotion as c

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_urdf import prepare


def main():
    folder = ROOT / 'outputs/assets/cumotion'
    folder.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(prepare())
    robot = tree.getroot()
    names = json.loads((ROOT / 'ros2_ws/src/t701_moveit_config/config/joint_names.json').read_text())
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        config = yaml.safe_load((ROOT / f'external/reBot-Arm-T701-SDK-main/T701-HT_robot_param/T701-HT_{side}.yaml').read_text())
        for i, (name, sign) in enumerate(zip(config['kinematics']['joint_names'], config['kinematics']['joint_signs'])):
            limit = robot.find(f"joint[@name='{name}']/limit")
            bounds = [config['robot']['joint_limits'][k][i]*sign for k in ('lower', 'upper')]
            limit.set('lower', str(min(bounds)))
            limit.set('upper', str(max(bounds)))
        for suffix, x in [('tcp', .180), ('payload', .188)]:
            ET.SubElement(robot, 'link', name=f'{side}_{suffix}')
            joint = ET.SubElement(robot, 'joint', name=f'{side}_{suffix}_fixed', type='fixed')
            ET.SubElement(joint, 'parent', link=f'{prefix}_joint7_link')
            ET.SubElement(joint, 'child', link=f'{side}_{suffix}')
            ET.SubElement(joint, 'origin', xyz=f'{x} 0 0', rpy='0 0 0')
    tree.write(folder / 't701.urdf', encoding='utf-8', xml_declaration=True)
    cache = folder / 'sphere_fit.json'
    if cache.exists():
        fit = json.loads(cache.read_text())
    else:
        fit = {}
        for link in robot.findall('link'):
            collision = link.find('collision')
            if collision is None:
                continue
            mesh_path = Path(collision.find('geometry/mesh').get('filename'))
            mesh = trimesh.load_mesh(mesh_path, process=True)
            print('Fitting', link.get('name'), len(mesh.faces), flush=True)
            generator = c.create_collision_sphere_generator(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32))
            spheres = generator.generate_spheres(24 if 'gripper' not in link.get('name') else 12, 0.)
            origin = collision.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            transform = trimesh.transformations.euler_matrix(*rpy)[:3, :3]
            rows = [{'center': (transform @ np.asarray(s.center) + xyz).tolist(), 'radius': float(s.radius)} for s in spheres]
            if not rows:
                raise RuntimeError('No spheres for ' + link.get('name'))
            fit[link.get('name')] = rows
        cache.write_text(json.dumps(fit, indent=2))
    ignored = {}
    srdf = ET.parse(ROOT / 'ros2_ws/src/t701_moveit_config/config/t701.srdf')
    for pair in srdf.findall('disable_collisions'):
        ignored.setdefault(pair.get('link1'), []).append(pair.get('link2'))
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        ignored[f'{side}_payload'] = [f'{prefix}_gripper{f}_link' for f in ('A', 'B')] + [f'{prefix}_joint7_link']
    right = np.array([-.47787269, -1.26479591, .69138553, -1.65971661, -1.32694088, -.27872627, 2.97318463])
    defaults = dict(zip(names, np.r_[right * [1,-1,-1,1,-1,-1,1], right].tolist()))
    for mode, gap, held in [('open', .075, False), ('held', .027, True)]:
        positions = dict(defaults)
        for prefix in ('l', 'r'):
            positions[f'A_{prefix}_gripperA'] = gap/2
        self_geometry = dict(fit)
        if held:
            for side in ('left', 'right'):
                self_geometry[f'{side}_payload'] = [{'center': [0., 0., 0.], 'radius': float(np.sqrt(3)*.035/2)}]
        # Fingers have object-specific allowed contacts in MoveIt/SDK. These two
        # exact checkers remain authoritative; the GPU world model omits fingers.
        world_geometry = {name: spheres for name, spheres in fit.items() if 'gripper' not in name}
        data = {'format': 'xrdf', 'format_version': 2.0, 'default_joint_positions': positions,
                'cspace': {'joint_names': names, 'acceleration_limits': [2.]*14, 'jerk_limits': [100.]*14},
                'tool_frames': ['left_tcp', 'right_tcp'],
                'world_collision': {'geometry': 'world'},
                'self_collision': {'geometry': 'self', 'ignore': ignored},
                'geometry': {'world': {'spheres': world_geometry}, 'self': {'spheres': self_geometry}}}
        (folder / f't701_{mode}.xrdf').write_text(yaml.safe_dump(data, sort_keys=False))
        desc = c.load_robot_from_file(str(folder / f't701_{mode}.xrdf'), str(folder / 't701.urdf'))
        assert desc.num_cspace_coords() == 14
        print(mode, desc.num_cspace_coords(), desc.tool_frame_names(), flush=True)
    archive = ROOT / 'external/cumotion-standalone/cumotion-1.1.0-cuda13.0-windows-x86_64.zip'
    manifest = {'version': c.__version__, 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                'source': 'https://github.com/nvidia-isaac/cumotion/releases/tag/v1.1.0',
                'fitted_links': len(fit), 'sphere_count': sum(map(len, fit.values())),
                'world_fingers': 'checked by MoveIt FCL and independent SDK guard',
                'payloads': 'GPU self collision plus MoveIt attachment and SDK held-object checks'}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
