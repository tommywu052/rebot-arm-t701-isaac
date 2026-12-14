"""Compare an unexecuted native path's sphere distances with its CAD rejection."""
from pathlib import Path
import json,sys,re
import numpy as np
import cumotion as c
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
folder=ROOT/'outputs/multi-object-sorting/preflight-04';entry=json.loads((folder/'direct_plans.json').read_text())[0]
index=int(re.search(r"'first_unsafe_sample': (\d+)",entry['error']).group(1));q=np.array(entry['path'][index])
robot=c.load_robot_from_file(str(folder/'t701_world_grippers_right_pick.xrdf'),str(ROOT/'outputs/assets/cumotion/t701.urdf'))
world=c.create_world();view=world.add_world_view();obstacle=next(o for o in entry['objects'] if o['name']=='nvblox_obstacle_1')
box=c.create_obstacle(c.Obstacle.Type.CUBOID);box.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(obstacle['size']))
handle=world.add_obstacle(box,c.Pose3(c.Rotation3.from_matrix(np.eye(3)),np.array(obstacle['position'])));view.update()
inspector=c.create_robot_world_inspector(robot,view);world_inspector=c.create_world_inspector(view)
positions=inspector.world_collision_sphere_positions(q);radii=inspector.world_collision_sphere_radii()
rows=[{'frame':inspector.world_collision_sphere_frame_name(i),'distance_m':float(world_inspector.distance_to(handle,p)-radii[i])} for i,p in enumerate(positions)]
from t701_pick.sdk_client import SDKArmClient
arm=SDKArmClient(port=18712,side='right');native_tcp=robot.kinematics().pose(q,'right_tcp').matrix();sdk_tcp=arm.fk(q[7:]);arm.close()
joint7=sdk_tcp.copy();joint7[:3,3]-=joint7[:3,:3]@np.array([.180,0,0])
expected_finger=joint7[:3,3]+joint7[:3,:3]@np.array([.11315,-.017-entry['openings']['right']/2,0])
native_finger=robot.kinematics().position(q,'r_gripperA_link')
report={'coal_error':entry['error'],'path_sample':index,'native_min_sphere_distance_m':min(v['distance_m'] for v in rows),
        'native_gripper_a_min_distance_m':min(v['distance_m'] for v in rows if v['frame']=='r_gripperA_link'),
        'tcp_native_vs_sdk_max_error':float(np.max(np.abs(native_tcp-sdk_tcp))),
        'finger_frame_position_error_m':float(np.linalg.norm(native_finger-expected_finger)),
        'closest_spheres':sorted(rows,key=lambda v:v['distance_m'])[:8]}
print(json.dumps(report,indent=2));(folder/'native_gripper_audit.json').write_text(json.dumps(report,indent=2))
