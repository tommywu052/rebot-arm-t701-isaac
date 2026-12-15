"""Same synthetic T701 TCP positions for old and new pickup IK. No simulated grabs here."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.bottle_ik import elbow_seeds,margin,vertical
from t701_pick.sdk_client import SDKArmClient
from t701_pick.task import TOOL_DOWN


def previous(arm,tcp,ready):
    log=[]
    for sign in [1,-1]:
        r=tcp[:3,:3]@np.diag([1,sign,sign])
        for name,q in [('ready',ready),('mid',(arm.lower+arm.upper)/2),('reference',None)]:
            try:
                p=tcp[:3,3]
                if name!='ready':
                    stage='contact'
                    q=arm.ik(p,r,q,iterations=1000,qp_iterations=0)
                stage='above'
                q=arm.ik(p+[0,0,.106],r,q,iterations=1000,qp_iterations=200)
                stage='contact_from_above'
                arm.ik(p,r,q,iterations=1000,qp_iterations=200)
                return True,log
            except RuntimeError as ex:
                log.append(dict(symmetry=sign,seed=name,failed=stage,reason=str(ex)))
    return False,log


def run(arm,out):
    assert not arm.metadata['hardware_initialized']
    ready=arm.ik([.24,-.34,.2375],TOOL_DOWN)
    rows=[]
    for angle in [-14,*range(-90,91,15)]:
        tcp=np.eye(4)
        tcp[:3,3]=[.320,-.196,.1325]
        tcp[:3,:3]=Rotation.from_euler('z',angle,degrees=True).as_matrix()@TOOL_DOWN
        seeds=elbow_seeds(arm,tcp[:3,3]+[0,0,.106],tcp[:3,:3],1440)
        best=seeds[margin(arm,seeds).min(1).argmax()]
        ok,log=previous(arm,tcp,ready)
        line=None
        for high,sign in [(False,1),(False,-1),(True,1),(True,-1)]:
            candidate=tcp@np.diag([1,sign,sign,1])
            try:
                line=vertical(arm,candidate,.106,high,ready)
                break
            except (ValueError,RuntimeError):
                continue
        row=dict(yaw_deg=angle,old_endpoints=ok,new_line=line is not None,old_errors=log,
                 unflipped_above_best_seed=best.tolist(),
                 unflipped_approx_margin_rad=float(margin(arm,best).min()))
        if line is not None:
            poses=np.array([arm.fk(q) for q in line])
            ref=np.repeat(candidate[None],25,axis=0)
            ref[:,2,3]+=np.linspace(0,.106,25)
            err=Rotation.from_matrix(poses[:,:3,:3]@ref[:,:3,:3].transpose(0,2,1)).magnitude()
            row.update(flip=sign,branch='upper' if high else 'lower',
                       margin_rad=float(margin(arm,line).min()),max_delta_q_rad=float(abs(np.diff(line,axis=0)).max()),
                       max_xyz_mm=float(np.linalg.norm(poses[:,:3,3]-ref[:,:3,3],axis=1).max()*1000),
                       max_angle_deg=float(np.degrees(err.max())),sdk_q=line.tolist())
        rows.append(row)
        print(angle,ok,row['new_line'],row.get('branch'),flush=True)
        (out/'ik-comparison.json').write_text(json.dumps(dict(tcp_xyz_m=tcp[:3,3].tolist(),
                approach_m=.106,joint_min=arm.lower.tolist(),joint_max=arm.upper.tolist(),cases=rows),indent=2))
    fields=['yaw_deg','old_endpoints','new_line','branch','flip','margin_rad','max_delta_q_rad',
            'max_xyz_mm','max_angle_deg','unflipped_approx_margin_rad']
    with (out/'ik-comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(sorted(rows,key=lambda r:r['yaw_deg']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--port',type=int,default=18712)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    arm=SDKArmClient(port=a.port,timeout=180)
    try:
        run(arm,a.out)
    finally:
        arm.close()
