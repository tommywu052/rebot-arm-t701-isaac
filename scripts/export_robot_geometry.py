"""Measured joint state -> URDF camera extrinsics and robot self-filter boxes.

Simulation-only offline Pinocchio. No scene object transforms are read.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pinocchio as pin
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.collision import DualCollisionGuard
from t701_pick.geometry import optical_pose
p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
state=json.loads(a.state.read_text());guard=DualCollisionGuard(ROOT/'external/reBot-Arm-T701-SDK-main',full_mesh=True)
q=guard.configuration(state);pin.updateGeometryPlacements(guard.model,guard.data,guard.geometry,guard.geom_data,q);pin.updateFramePlacements(guard.model,guard.data)
boxes=[]
for geometry,transform in zip(guard.geometry.geometryObjects,guard.geom_data.oMg):
    vertices=np.asarray(geometry.geometry.vertices())
    low,high=vertices.min(axis=0),vertices.max(axis=0);center=(low+high)/2
    boxes.append({'name':geometry.name,'center':(transform.translation+transform.rotation@center).tolist(),
                  'rotation':transform.rotation.tolist(),'size':(high-low+.012).tolist()})
wrists={}
for side in ('left','right'):
    frame=guard.data.oMf[guard.model.getFrameId(side[0]+'_joint7_link',pin.BODY)]
    world=np.eye(4);world[:3,:3]=frame.rotation;world[:3,3]=frame.translation
    wrists[side]={'world_from_optical':(world@optical_pose([.105,0,.05],[.235,0,0])).tolist(),
                  'K':[[320,0,320],[0,320,240],[0,0,1]],'resolution_hw':[480,640]}
a.output.write_text(json.dumps({'source':'URDF CAD and measured model-coordinate joint state','hardware_initialized':False,
                               'robot_boxes':boxes,'wrists':wrists},indent=2))
