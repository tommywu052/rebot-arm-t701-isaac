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
guard=DualCollisionGuard(ROOT/'external/reBot-Arm-T701-SDK-main',full_mesh=True)

def geometry_at(state):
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
    return {'source':'URDF CAD and measured model-coordinate joint state','hardware_initialized':False,
            'robot_boxes':boxes,'wrists':wrists}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--state',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--stream',action='store_true')
    a=p.parse_args()
    if a.stream:
        for line in sys.stdin:
            job=json.loads(line)
            out=Path(job['output'])
            out.write_text(json.dumps(geometry_at(job['state'])))
            print('READY',flush=True)
    else:
        if not (a.state and a.output):p.error('Supply --state and --output')
        a.output.write_text(json.dumps(geometry_at(json.loads(a.state.read_text())),indent=2))
