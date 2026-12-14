"""Read-only vendor SDK reachability survey; no simulation or hardware commands."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.stack_plan import flat_object_pose,destination_tcp
r=json.loads((ROOT/'outputs/snack-sorting/trial-16/sorting_report.json').read_text())
rows=[]
for name,row in r['objects'].items():
 arm=SDKArmClient(port=18712,side=row['arm']);pose=np.array(row['world_from_object']);grasp=np.array(row['world_from_tcp'])
 for x in [.24,.30,.36,.42,.48,.54,.60]:
  for y in [.20,.28,.36,.44,.52]:
   yy=y if row['arm']=='left' else -y
   target=destination_tcp(grasp,pose,flat_object_pose(pose,[x,yy],.118,yaw=np.arctan2(pose[1,0],pose[0,0])))
   result={'side':row['arm'],'x':x,'y':yy,'success':False}
   for seed in [row['grasp_selection']['pregrasp_q'],None]:
    try:
     q=arm.ik(target[:3,3],target[:3,:3],seed,iterations=300,qp_iterations=0)
     above=arm.ik(target[:3,3]+[0,0,.10],target[:3,:3],q,iterations=600,qp_iterations=0)
     result.update(success=True,q=q.tolist(),above_q=above.tolist());break
    except RuntimeError:pass
   rows.append(result);print(json.dumps({k:v for k,v in result.items() if k not in ('q','above_q')}),flush=True)
 arm.close()
(ROOT/'outputs/multi-workspace-probe.json').write_text(json.dumps(rows,indent=2))
