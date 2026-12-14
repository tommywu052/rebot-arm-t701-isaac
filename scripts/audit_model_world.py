"""Inspect a failed prototype interval against each native world obstacle."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cumotion as c
from t701_pick.native_esdf import NativeEsdf
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--map',type=Path,required=True);a=p.parse_args()
entry=next(e for e in json.loads((a.folder/'direct_plans.json').read_text()) if e.get('error'))
call=entry['plans'][-1]['native'];index=int(call['id'].rsplit(':',1)[1])
robot=c.load_robot_from_file(str(a.folder/('t701_world_grippers_'+call['mode']+'.xrdf')),str(ROOT/'outputs/assets/cumotion/t701.urdf'))
world=c.create_world();view=world.add_world_view();handles=[]
for item in [{'name':'table','position':[.47,0,.075],'size':[.6,1.24,.05]}]+entry['objects']:
    if item.get('held_by') or item.get('allow_gripper'):continue
    box=c.create_obstacle(c.Obstacle.Type.CUBOID);box.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(item['size']))
    h=world.add_obstacle(box,c.Pose3(c.Rotation3.from_matrix(np.array(item.get('rotation',np.eye(3)))),np.array(item['position'])))
    handles.append((item['name'],h))
esdf=NativeEsdf(a.map);handles.append(('nvblox_ESDF',esdf.attach(world)));view.update()
inspector=c.create_robot_world_inspector(robot,view);wi=c.create_world_inspector(view);rows=[]
for label,q in [('start',entry['requested_waypoints'][index]),('goal',entry['requested_waypoints'][index+1])]:
    xyz=inspector.world_collision_sphere_positions(np.array(q));radii=inspector.world_collision_sphere_radii()
    for name,h in handles:
        distances=np.array([wi.distance_to(h,point) for point in xyz])-radii
        i=int(np.argmin(distances))
        rows.append({'endpoint':label,'obstacle':name,'frame':inspector.world_collision_sphere_frame_name(i),
                     'clearance_m':float(distances[i]),'sphere_world':xyz[i].tolist()})
result={'unexecuted_prototype':True,'phase':entry['phase'],'native_call':call,
        'nearest_pairs':sorted(rows,key=lambda r:r['clearance_m'])[:12]}
(a.folder/'failed_interval_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
