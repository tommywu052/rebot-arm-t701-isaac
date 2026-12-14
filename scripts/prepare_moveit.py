"""Generate Linux-native planning assets from the pinned SDK, without editing it."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    sdk = ROOT / 'external/reBot-Arm-T701-SDK-main'
    source = sdk / 'T701-HT_URDF/urdf/T701-HT-gripper.urdf'
    tree = ET.parse(source)
    robot = tree.getroot()
    robot.set('name', 't701')
    for mesh in robot.findall('.//mesh'):
        mesh.set('filename', (source.parent / mesh.get('filename')).resolve().as_uri())
    config = ROOT / 'ros2_ws/src/t701_moveit_config/config'
    names = []
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        data = yaml.safe_load((sdk / f'T701-HT_robot_param/T701-HT_{side}.yaml').read_text())
        for index, (name, sign) in enumerate(zip(data['kinematics']['joint_names'], data['kinematics']['joint_signs'])):
            names.append(name)
            limit = robot.find(f"joint[@name='{name}']/limit")
            a, b = (data['robot']['joint_limits'][key][index] * sign for key in ('lower', 'upper'))
            limit.set('lower', str(min(a, b)))
            limit.set('upper', str(max(a, b)))
            limit.set('velocity', '1.0')
        ET.SubElement(robot, 'link', name=f'{side}_tcp')
        joint = ET.SubElement(robot, 'joint', name=f'{side}_tcp_fixed', type='fixed')
        ET.SubElement(joint, 'parent', link=f'{prefix}_joint7_link')
        ET.SubElement(joint, 'child', link=f'{side}_tcp')
        ET.SubElement(joint, 'origin', xyz='0.180 0 0', rpy='0 0 0')
    tree.write(config / 't701.urdf', encoding='utf-8', xml_declaration=True)
    semantic = ET.Element('robot', name='t701')
    for side in ('left', 'right'):
        group = ET.SubElement(semantic, 'group', name=f'{side}_arm')
        ET.SubElement(group, 'chain', base_link='base_link', tip_link=f'{side}_tcp')
        hand = ET.SubElement(semantic, 'group', name=f'{side}_gripper')
        prefix = side[0]
        for finger in ('A', 'B'):
            ET.SubElement(hand, 'joint', name=f'A_{prefix}_gripper{finger}')
        ET.SubElement(semantic, 'end_effector', name=f'{side}_hand', parent_link=f'{prefix}_joint7_link',
                      group=f'{side}_gripper', parent_group=f'{side}_arm')
    dual = ET.SubElement(semantic, 'group', name='both_arms')
    for side in ('left', 'right'):
        ET.SubElement(dual, 'group', name=f'{side}_arm')
    for joint in robot.findall('joint'):
        ET.SubElement(semantic, 'disable_collisions', link1=joint.find('parent').get('link'),
                      link2=joint.find('child').get('link'), reason='Adjacent')
    for prefix in ('l', 'r'):
        ET.SubElement(semantic, 'disable_collisions', link1=f'{prefix}_joint5_link',
                      link2=f'{prefix}_joint7_link', reason='Structural CAD overlap; same exclusion as SDK guard')
    ET.ElementTree(semantic).write(config / 't701.srdf', encoding='utf-8', xml_declaration=True)
    (config / 'joint_names.json').write_text(json.dumps(names))
    print('Prepared MoveIt model:', config)


if __name__ == '__main__':
    main()
