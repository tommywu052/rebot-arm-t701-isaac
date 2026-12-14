from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.stack_plan import flat_object_pose,destination_tcp
r=json.loads((ROOT/'outputs/snack-sorting/trial-16/sorting_report.json').read_text())
out=[]
for name,row in r['objects'].items():
 a=SDKArmClient(port=18712,side=row['arm']);pose=np.array(row['world_from_object']);grasp=np.array(row['world_from_tcp'])
 for x in [.24,.27,.30,.33,.36]:
  t=destination_tcp(grasp,pose,flat_object_pose(pose,[x,0],.118))
  result={'object':name,'x':x,'success':False}
  for seedname,seed in [('pregrasp',row['grasp_selection']['pregrasp_q']),('midpoint',(a.lower+a.upper)/2),('reference',None)]:
   try:
    q=a.ik(t[:3,3],t[:3,:3],seed,iterations=600,qp_iterations=0)
    above=a.ik(t[:3,3]+[0,0,.12],t[:3,:3],q,iterations=1000,qp_iterations=200)
    result.update(success=True,seed=seedname,q=q.tolist(),above_q=above.tolist());break
   except RuntimeError as e:result['error']=str(e)
  out.append(result);print(json.dumps(result),flush=True)
 a.close()
(ROOT/'outputs/stack-workspace-probe.json').write_text(json.dumps(out,indent=2))
