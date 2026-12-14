"""Compare native wrist coverage at a CAD-rejected, unexecuted path sample."""
from pathlib import Path
import json,re
import numpy as np
import yaml
import cumotion as c
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'outputs/multi-object-sorting/preflight-09'
entry=json.loads((folder/'direct_plans.json').read_text())[-1]
index=int(re.search(r"'first_unsafe_sample': (\d+)",entry['error']).group(1));q=np.array(entry['path'][index])
path=folder/'t701_world_grippers_right_released.xrdf';description=yaml.safe_load(path.read_text())
dense=json.loads((ROOT/'outputs/assets/cumotion/world_wrists_5mm.json').read_text())
description['geometry']['world']['spheres'].update(dense['spheres'])
new_path=folder/'audit_dense_wrists.xrdf';new_path.write_text(yaml.safe_dump(description,sort_keys=False))
obstacle=next(o for o in entry['objects'] if o['name']=='nvblox_obstacle_1')
world=c.create_world();view=world.add_world_view();box=c.create_obstacle(c.Obstacle.Type.CUBOID)
box.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(obstacle['size']))
handle=world.add_obstacle(box,c.Pose3(c.Rotation3.from_matrix(np.eye(3)),np.array(obstacle['position'])));view.update()
wi=c.create_world_inspector(view);rows=[]
for label,model in [('previous',path),('dense_world_wrists',new_path)]:
    robot=c.load_robot_from_file(str(model),str(ROOT/'outputs/assets/cumotion/t701.urdf'))
    inspector=c.create_robot_world_inspector(robot,view)
    xyz=inspector.world_collision_sphere_positions(q);radii=inspector.world_collision_sphere_radii()
    indices=[i for i in range(len(xyz)) if inspector.world_collision_sphere_frame_name(i)=='r_joint7_link']
    distance=min(float(wi.distance_to(handle,xyz[i])-radii[i]) for i in indices)
    rows.append({'model':label,'wrist_sphere_count':len(indices),'minimum_wrist_clearance_m':distance})
report={'unexecuted_path_sample':index,'original_CAD_guard':entry['error'],'models':rows,'dense_surface_coverage':dense['coverage']}
(folder/'native_wrist_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
assert rows[0]['minimum_wrist_clearance_m']>0 and rows[1]['minimum_wrist_clearance_m']<0
