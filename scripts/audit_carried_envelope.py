"""Inspect model-world clearance at an unexecuted transfer endpoint."""
from pathlib import Path
import sys,json,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cumotion as c
from t701_pick.native_esdf import NativeEsdf
p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');args=p.parse_args()
folder=ROOT/'outputs/multi-object-sorting/preflight-08'
entry=json.loads((ROOT/('outputs/multi-object-sorting/preflight-08' if args.release else 'outputs/multi-object-sorting/preflight-07')/'direct_plans.json').read_text())[-1]
robot=c.load_robot_from_file(str(folder/('t701_world_grippers_right_released.xrdf' if args.release else 't701_world_grippers_right_carry.xrdf')),str(ROOT/'outputs/assets/cumotion/t701.urdf'))
world=c.create_world();view=world.add_world_view();handles=[]
for item in [{'name':'table','position':[.47,0,.075],'size':[.6,1.24,.05]}]+entry['objects']:
    if item.get('held_by') or item.get('allow_gripper'):continue
    box=c.create_obstacle(c.Obstacle.Type.CUBOID);box.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(item['size']))
    handle=world.add_obstacle(box,c.Pose3(c.Rotation3.from_matrix(np.array(item.get('rotation',np.eye(3)))),np.array(item['position'])))
    handles.append((item['name'],handle))
esdf=NativeEsdf(ROOT/'outputs/multi-object-sorting/design-01/nvblox/esdf.npz');handles.append(('esdf',esdf.attach(world)))
view.update();inspector=c.create_robot_world_inspector(robot,view);wi=c.create_world_inspector(view)
rows=[]
for endpoint,q in [('start',entry['requested_waypoints'][0]),('goal',entry['requested_waypoints'][-1])]:
    xyz=inspector.world_collision_sphere_positions(np.array(q));radii=inspector.world_collision_sphere_radii()
    indices=[i for i in range(len(xyz)) if inspector.world_collision_sphere_frame_name(i) in (('r_gripperA_link','r_gripperB_link') if args.release else ('right_payload',))]
    for name,handle in handles:
        values=[(float(wi.distance_to(handle,xyz[i])-radii[i]),i) for i in indices]
        distance,index=min(values)
        rows.append({'endpoint':endpoint,'obstacle':name,'distance_m':distance,'sphere_world':xyz[index].tolist()})
report={'source':'unexecuted prototype, release' if args.release else 'unexecuted prototype preflight-07 transfer with preflight-08 envelope','closest':sorted(rows,key=lambda r:r['distance_m'])[:12]}
print(json.dumps(report,indent=2));(folder/('release_envelope_audit.json' if args.release else 'carried_envelope_audit.json')).write_text(json.dumps(report,indent=2))
