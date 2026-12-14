"""Survey physical IK using real SDK, position/yaw space only."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from scipy.spatial.transform import Rotation
rows=[]
for side in ('left','right'):
 arm=SDKArmClient(port=18712,side=side)
 for x in [.22,.28,.34,.40,.46]:
  for y in [.16,.23,.30,.37,.44,.51]:
   yy=y if side=='left' else -y;valid=[]
   for yaw in range(0,180,15):
    angle=np.deg2rad(yaw);rot=np.column_stack(([0,0,-1],[np.cos(angle),np.sin(angle),0],[np.sin(angle),-np.cos(angle),0]))
    for sign in (1,-1):
     rr=rot@np.diag([1,sign,sign])
     try:
      q=arm.ik([x,yy,.128],rr,None,iterations=350,qp_iterations=0)
      above=arm.ik([x,yy,.228],rr,q,iterations=600,qp_iterations=0)
      valid.append(yaw);break
     except RuntimeError:pass
   row={'side':side,'x':x,'y':yy,'closing_yaws_deg':valid};rows.append(row);print(json.dumps(row),flush=True)
 arm.close()
(ROOT/'outputs/multi-orientations-probe.json').write_text(json.dumps(rows,indent=2))
